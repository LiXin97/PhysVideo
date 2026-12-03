#!/usr/bin/env python3
"""EXP-109c readout: the "PhysAgent + VLM judge" row of Table 4 after its 107 crashed tasks were rerun (a crash is retried from
scratch, up to 3 attempts, the first attempt that does not crash counts; 8 tasks get a new input image). Drafted 2026-11-10 for
research review, before any EXP-109c result exists.

Binding rules: exp/queue/EXP-109c.md ("spec"; sec. 2, 3, 5, 6) and docs/DECISIONS.md D-656 add. 3-7 ("n3".."n7"), which override it:
  n4 (3)   Table 4 uses the MAIN reading (sec. 2 input images, runs A_subset100 / B_uh). The CONTRAST reading (original images,
           runs A_orig / B_orig) is computed in the same read and printed beside it; the difference is descriptive only.
  n4 (2)   attempt = number of cases/<task>__try<k>/ dirs + 1; void count = number of void/<task>/<n>/ dirs (each with why.json;
  n6       there is no void.jsonl). A task whose counted case_end.json has voids >= 3, or kind infra_giveup, is HELD: it enters
           no reading until research rules on it (E109C_RULINGS). Listed types cannot be re-ruled (see RULINGS below).
  n7       planner bf16, TP8: run.json's planner_cmdline must hold /tmp/models/Qwen3.5-397B-A17B-bf16 and --tensor-parallel-size 8.
Old row merged into (published, read-only): subset100 = exp/results/EXP-081b/table/per_task.jsonl (Table 4 Pass / Indep. / Unmeas. /
Calls, D-486 add. 1); unseen300, hard76 = CK/EXP-109/physagent/table_*/per_task.jsonl (Table 4 Unseen / Hard, D-655; readpa.json).
No old reader can be imported (readpa.py, read081b.py and pa_b_table.py all run at module level); the pieces used here are copied with
their source lines, and every run (dry or real) asserts that the copies reproduce the saved old row and the old per-task statuses.
Ours (paired differences) = Table 4 row "Qwen3.5-397B + Ours" (paper/tables/gen/main_compact.tex; paper/tools/make_main_compact.py
l.267): subset = EXP-032 locked b8 (read081b.py l.13-16); Unseen = EXP-052 per_task_pass A_locked; Hard = EXP-061 bf16 R9 (see SRC).

usage (always python3 -I; exit 0 done, 1 a stop, 2 refused):
  E109C_DRY=1 <env> python3 -I read109c.py     structure only: no PhysAgent pass / fail evaluated, task ids only for missing,
                                               extra, duplicate or held tasks, nothing written
  <env> python3 -I <PV>/readouts/readouts/e109c/read109c.py | tee read109c_out.txt
                                               the one real read per split: only from the canonical path, only when this file is
                                               tracked, committed and unmodified (checked before any rerun input is opened);
                                               refuses if read109c_<split>.json or .lock exists; the .lock is made with O_EXCL
E109C_DRY must be unset (real read) or exactly 1; any other value is refused.
env (all required for the splits named; nothing has a default):
  E109C_SPLITS            comma list, each of subset100, unseen300, hard76 at most once (spec 3: each read once, both readings in it)
  E109C_<R>_RUN           run dir (cases/, void/; the scheduler's PA_B_RUN)           R in A, B (main), A_ORIG, B_ORIG (contrast)
  E109C_<R>_INPUTS        inputs dir: inputs.jsonl + <task>.png (the scheduler's PA_B_INPUTS)
  E109C_<R>_SCORE         dir with selector/picks.json, measure/{m014,gate,mind}_rs_<n>.jsonl, optional measure_incr/m014_rs_incr.jsonl
  E109C_<R>_SYNC          dir with <task>.tgz (the scheduler's dirname(PA_B_RUN)/sync)
  E109C_TABLE_<S>_<READ>  pa_b_table.py per_task.jsonl, S in SUBSET100, UNSEEN300, HARD76, READ in MAIN, ORIG (ORIG only where the
                          split has a swapped task: not HARD76). A table may also hold the other split's tasks of the same run.
  E109C_RUN_JSON          exp/results/EXP-109c/run.json (keys below)
  E109C_SCORE_PKG_SHA     the scoring code package sha the runner sent before scoring (spec 3); must equal run.json's
  E109C_RULINGS           research's per-task rulings on held tasks, one '<R> <task> <verdict> <ref>' per line ('#' comments; an
                          empty file means none); ref D-<n> or D-<n>+<m>: the DECISIONS entry (addendum m) that rules it, which must
                          name the task in the committed decision log; the file itself must be committed (both checked in a real read). verdict: read = the counted attempt stands (only for a held task whose counted kind is
                          ok or flow_crash); infra = a fault, no result (stops: the task cannot enter a reading); method = the
                          method's own result (only for infra_giveup; stops: spec 3 has no Calls rule for it); old = the rerun gave no usable
                          result, the task keeps its OLD EXP-109 row unchanged in the merged row (main and contrast; status, clips,
                          Calls as the old reading counts them; denominators unchanged). Only for (a) a held task whose counted kind
                          is infra_giveup, or (b) a task with no counted case_end.json and at least one void dir (it has no INFO
                          row otherwise; without an old ruling a missing case_end still stops as run_present), and only for a
                          task of a split being read. Refused on a counted ok / flow_crash, on a task with no void, on any other
                          task. Its voided attempts stay in the cost totals (excluded from Calls like other voids). Repeats stop.
  E109C_SYNTHETIC_ROOT    tests only (test109c.py): a fixture dir under this script's dir holding SYNTHETIC_FIXTURE; every rerun path
                          must lie inside it, outputs go to <root>/out, the git check runs on <root>/repo/read109c.py, which must be
                          byte-identical to this file. Old and Ours sources are always the real published files.
run.json keys read (one block per run under "runs", named A_subset100, B_uh, A_orig, B_orig, spec 6): planner_cmdline (a string,
or a list of strings, one per planner process; tokens split on whitespace), code_batch ("eaaeed2", spec 2), score_commit ("",
spec 3), score_pkg_sha256 (= E109C_SCORE_PKG_SHA), sched_commit (a commit of this repo; must contain and carry the same
tools/exp109/pa109c_sched.py as the frozen version, the version research reviewed in n6).
"""
import collections, glob, gzip, hashlib, json, os, re, stat, subprocess, sys, tarfile, time
from decimal import Decimal, ROUND_HALF_UP

sys.dont_write_bytecode = True  # no .pyc next to shared code
import numpy as np  # noqa: E402

C = collections.Counter
ENV = os.environ.get
DRY_RAW = ENV("E109C_DRY")    # unset = real read, "1" = dry; anything else is refused (a mistyped flag must not spend the read)
DRY = DRY_RAW == "1"
SYNTH = ENV("E109C_SYNTHETIC_ROOT", "")
PV_REAL =os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK_REAL = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
HERE_REL = "readouts/readouts/e109c"
CANON = f"{PV_REAL}/{HERE_REL}/read109c.py"          # the only copy that may do a real read
OUTDIR_REAL = f"{PV_REAL}/{HERE_REL}"                  # fixed; never derived from where the script sits
RERUN_ROOTS_REAL = (f"{CK_REAL}/EXP-109c", f"{PV_REAL}/exp/results/EXP-109c")  # spec 6: where rerun inputs may live
sys.path.insert(0, PV_REAL + "")                  # the pass rule is the real library in every mode
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

SPLITS_ALL = ("subset100", "unseen300", "hard76")
DEN = {"subset100": 100, "unseen300": 300, "hard76": 76}   # spec 3: Pass 100, Unseen 300, Hard 76; Indep. 80
IND_DEN = 80
STAGE_OF = {"subset100": "A", "unseen300": "B", "hard76": "B"}
SPLIT_N = {"subset100": 20, "unseen300": 82, "hard76": 5}  # spec 1
MAIN_OF, ORIG_OF = {"A": "A", "B": "B"}, {"A": "A_ORIG", "B": "B_ORIG"}
RUNS = ("A", "B", "A_ORIG", "B_ORIG")
RUN_NAME = {"A": "A_subset100", "B": "B_uh", "A_ORIG": "A_orig", "B_ORIG": "B_orig"}  # spec 6 dir names = run.json block names
STAGE_RUN = {"A": "A", "B": "B", "A_ORIG": "A", "B_ORIG": "B"}
TASKS_SHA16 = "13c517a4493ca2e9"   # spec 1
SWAP_SHA16 = "6ca46f0f5bda769e"    # exp/results/EXP-109c/inputs_new.jsonl as research reviewed it (n6)
SCHED_REVIEWED = "a90c9783686effe35a137846a218796bfcea9d14"  # n6 "addendum": the scheduler patch the authors reviewed
SCHED_FILE = "tools/exp109/pa109c_sched.py"
PLANNER_MODEL = "/tmp/models/Qwen3.5-397B-A17B-bf16"         # n7: CK/EXP-081/serve_397b_81.sh l.4
CODE_BATCH, SCORE_COMMIT = "eaaeed2", "91b90ec"              # spec 2 ("unchanged"), spec 3
VERS = {"m014": {"measure_version": "m0.1.4"}, "gate": {"gate_version": "g0.1"}, "mind": {"measure_version": "m-ind-v1.1", "commit": "f00ba03"}}
MASK = b"Stopping before SAM3D because the mask gate was rejected"  # pa_b_table.py l.56
ANSI = re.compile(rb"\x1b\[[0-9;]*m")                                # pa_b_table.py l.18, applied to bytes
UNMEAS = ("crash_noclip", "infra_missing", "unmeasurable", "mask_reject_clip")  # Table 4: Unmeas. 96 = 20 no clip + 66 + 10 mask-rejected
READ_ST = ("pass", "measure_fail", "gate_fail", "unmeasurable", "mask_reject_clip", "crash_noclip")
TRY_RE = re.compile(r"^(.+)__try(\d+)$")
E61 = f"{PV_REAL}/exp/results/EXP-061"
SRC = dict(
    tasks=f"{PV_REAL}/exp/queue/EXP-109c_tasks.txt",
    swap=f"{PV_REAL}/exp/results/EXP-109c/inputs_new.jsonl", swap_dir=f"{PV_REAL}/exp/results/EXP-109c",
    in81=f"{CK_REAL}/EXP-081b/inputs/inputs.jsonl", in109=f"{CK_REAL}/EXP-109/physagent/inputs/inputs.jsonl",
    t81=f"{PV_REAL}/exp/results/EXP-081b/table/per_task.jsonl", r81=f"{CK_REAL}/EXP-081b/run",
    t109=f"{CK_REAL}/EXP-109/physagent/table_*/per_task.jsonl", r109=f"{CK_REAL}/EXP-109/physagent",
    readpa=f"{PV_REAL}/readouts/readouts/e109/readpa.json",
    out081=f"{PV_REAL}/readouts/readouts/e081b/read081b_out.txt",
    tab4=f"{PV_REAL}/paper/tables/gen/main_compact.tex", hidden=f"{PV_REAL}/data/physspec/v1/hidden",
    tab4_hdr=f"{PV_REAL}/paper/tables/main_results.tex",                                     # Table 4 header row: the column names, in printed order
    ours_rec=f"{CK_REAL}/EXP-032/e32-test-restricted-b8/scores.jsonl",                       # read081b.py l.13 (= read078_v1.py l.12)
    ours_ind=f"{PV_REAL}/exp/results/EXP-032/mind_006c_v2/per_task_b16_b4_b8_vlm_b8.json",   # read081b.py l.15-16, arm A-locked-b8
    ours_unseen=f"{PV_REAL}/exp/results/EXP-052/readout_052.json",                         # per_task_pass A_locked (tab4_delta rec.unseen src)
    ours_hard=[f"{E61}/readout_20261104/scores/c2sel-restricted.jsonl", f"{E61}/readout_20261105/scores/t43hs-bf16-restricted.jsonl"],  # e61_readout_bf16.py l.58 R9
    ours_hard_ref=[f"{E61}/readout_20261104/scores/c2sel-sim_only.jsonl", f"{E61}/readout_20261105/scores/t43hs-bf16-sim_only.jsonl"],  # bf16 R7, only to pin R9
    ours_hard_fp8=[f"{PV_REAL}/readouts/readouts/e061_hard/rescore/c2sel-fp8-restricted.jsonl",
                   f"{PV_REAL}/readouts/readouts/e061_hard/rescore/t43hs-restricted.jsonl"],  # the other 65.8 candidate (make_tab4_delta.py l.40-41)
    tab4_delta=f"{PV_REAL}/readouts/readouts/tab4_delta/tab4_delta.json",
    hard_tasks=[f"{CK_REAL}/EXP-061/c2sel/tasks_c2sel.txt", f"{CK_REAL}/EXP-061/c2sel/tasks_t43hs.txt"],
)

# ---------------------------------------------------------------- check registry: every stop has a name; tests trip each by name
CHECKS = {
    "load": "an input file loads without error",
    "env": "every env var the requested splits need is set and names an existing path",
    "env_where": "rerun paths lie where spec 6 puts them (synthetic: inside the fixture) and no two runs share a dir",
    "list_sha": "task list sha256[:16] is the frozen 13c517a4493ca2e9 (spec 1)",
    "list_shape": "task list: 107 unique tasks, 5 columns; A 20 subset100, B 82 unseen300 + 5 hard76",
    "swap_sha": "inputs_new.jsonl sha256[:16] is the reviewed 6ca46f0f5bda769e (n6)",
    "swap_shape": "8 swapped tasks: listed, missing_object/too_small, recon; image file sha = its row; new image != original (spec 8)",
    "orig_inputs": "every listed task has its original input row (EXP-081b / EXP-109 inputs.jsonl); split and input_source agree",
    "old_tables": "old per-task tables: one P1 and one P1-b8 row per task, 100 / 300 / 76 tasks, 80 single-event; listed tasks = old crashes",
    "old_raw": "copied status rule reproduces every old per-task status from the old raw rows (pa_b_table.py read_one)",
    "old_mask": "copied mask-gate scan reproduces EXP-081b's mask_rejected column on all 100 tasks",
    "old_row": "copied aggregation reproduces Table 4's PhysAgent cells and readpa.json's saved blocks and per-task statuses",
    "old_diff": "copied bootstrap reproduces read081b's saved Ours-minus-PhysAgent intervals (task order, draws)",
    "tab4": "Table 4 source has exactly one PhysAgent row and one 'Qwen3.5-397B + Ours' row, one cell per column named in its one header row",
    "ours_subset": "Ours subset sources reproduce Table 4 Pass 87.0 over the 100 and Indep. 56.3 over the 80",
    "ours_unseen": "Ours Unseen source (EXP-052 A_locked) covers the 300 and reproduces Table 4 86.3",
    "ours_hard": "Ours Hard = bf16 R9: covers the 76, reproduces 65.8 and tab4_delta rec.hard (row, ref 10.5, paired mean)",
    "runjson": "run.json: one block per run used, keys present, code_batch eaaeed2, score_commit <RUN_COMMIT>, score_pkg_sha256 as sent",
    "planner": "run.json planner_cmdline: bf16 model path and --tensor-parallel-size 8, no other TP, no fp8 (n7)",
    "sched": "run.json sched_commit contains <RUN_COMMIT> and carries the reviewed pa109c_sched.py",
    "cross_run": "no task's case dir sits in a main run of the other stage",
    "run_stray": "cases/ holds only <task>/ and <task>__try<k>/ of this run's tasks; void/ only this run's tasks",
    "run_present": "every task of the run has cases/<task>/case_end.json (exception: ruled old with >= 1 void dir)",
    "case_end": "counted case_end.json: task field = dir, kind in ok / flow_crash / infra_giveup",
    "attempt": "attempt in 1..3, = number of __try dirs + 1, tries = attempt (n4 2)",
    "try_dirs": "__try<k> dirs numbered 1..n (n <= 2), each a flow_crash with attempt k",
    "crash_final": "a counted flow_crash is the 3rd attempt",
    "clips": "a counted ok attempt has 8 clips, a counted flow_crash none (spec 3)",
    "voids": "void/<task>/ holds dirs 1..m, each with why.json naming the task and n; case_end voids = m (n6)",
    "giveup_voids": "an infra_giveup has voids >= 3",
    "inputs": "inputs.jsonl: exactly the run's tasks, prompts unchanged, its image_sha256 (if given) = the file",
    "image": "<task>.png sha256: the new image for the 8 swapped tasks in main runs, the original everywhere else",
    "sync": "every counted ok task: sync/<task>.tgz reads to the end; its seed members (out/<task>/seed<k>.mp4 or .../<task>/seed<k>.mp4, pa109_clips.py l.38) are seed0..seed7, each once, a regular file of size > 0",
    "agent_log": "every counted ok attempt has cases/<task>/agent.log, a regular non-empty file (the mask-gate flag is read from it)",
    "pick": "picks.json: only this run's tasks; every counted ok task has k in 0..7 and n = 8; no pick without clips",
    "rows": "each counted ok task: one m0.1.4 row and one gate row for the pick and for seed 0 (identical repeats allowed), m-ind too on subset single-event tasks; none for no-clip tasks, none foreign",
    "versions": "every score row: m0.1.4 / g0.1 / m-ind-v1.1 + <RUN_COMMIT> (spec 3)",
    "table": "per-task table: one P1 and one P1-b8 row per task, no foreign task; kind, tries, gen_calls, seed, code_batch agree",
    "rulings": "rulings file parses: '<R> <task> <verdict> <ref>', verdict read / infra / method / old, ref D-<n> or D-<n>+<m>, no repeat",
    "rulings_git": "real read: the rulings file is tracked, committed and unmodified (an empty file too)",
    "ruling_ref": "real read: each ruling's ref names an entry of the committed decision log, and the task id occurs inside it",
    "ruling_missing": "every held task (voids >= 3 or infra_giveup) has a ruling",
    "ruling_not_held": "no ruling on a task that is not held",
    "ruling_invalid": "read only on ok / flow_crash, method only on infra_giveup, old only on infra_giveup or a task with no case_end and >= 1 void, of a split being read (listed types are not re-ruled)",
    "ruling_infra": "no held task ruled infra (a fault has no result to merge)",
    "ruling_method": "no infra_giveup ruled method (spec 3 has no Calls rule for it; extend the reader first)",
    "reconcile": "statuses recomputed from score rows = the per-task table's (m014_rs, mind_rs; both arms)",
    "status_set": "every read task ends in a readable status (no no_row / no_pick / no_case_end / infra_missing)",
}
STOPS = []
OUTAGE = {}  # D-656 add. 12: per run, what the runner set aside under <run>/void_outage/<UTC>/ (not counted as voids or costs)
READ_ENTERED = [False]  # item 1 (coordinator, after Codex): set just before the first new_records call of a real read


def check(cid, ok, detail=None, where=""):
    """A failed check stops the read. detail is printed only on failure and is a count or, for pure structure (missing / extra /
    duplicate / held tasks), task ids -- never row content, never a pass count."""
    assert cid in CHECKS, cid
    w = f"[{where}] " if where else ""
    print(f"  {'ok  ' if ok else 'STOP'} [{cid}] {w}{CHECKS[cid]}" + (f" : {detail}" if not ok and detail is not None else ""), flush=True)
    if not ok:
        STOPS.append(f"{cid}@{where}" if where else cid)
    return bool(ok)


def info(msg):
    print(f"  info {msg}", flush=True)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def jload(p):
    return json.load(open(p))


def sha16b(b):
    return hashlib.sha256(b).hexdigest()[:16]


def sha256f(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def guarded(where, fn, *a):
    """A crash while loading is a stop; only the exception's type is printed (its text can carry row content)."""
    try:
        return fn(*a)
    except Exception as e:
        check("load", False, type(e).__name__, where)
        return None


def hu(num, den, q="0.1"):
    """printed cell, half-up (D-313), from exact integers: 1.25 -> 1.3, 56.25 -> 56.3"""
    return str((Decimal(num) * (100 if q == "0.1" else 1) / Decimal(den)).quantize(Decimal(q), ROUND_HALF_UP))


def hid(t):
    return jload(f"{SRC['hidden']}/{t.split('-')[1]}/{t}.json")


def tag(t):
    return t.split("-")[0]


# ---------------------------------------------------------------- copied from the old readers (none can be imported)
def boot(x):
    # readpa.py l.240-246 (= read081b.py l.19-22 before its rounding; make_tab4_delta.py l.14). Fresh default_rng(0), 10,000 resamples
    # of tasks, 95% percentile interval; unrounded (spec 3 judges an endpoint on the unrounded value).
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    n = len(x)
    m = x[rng.integers(0, n, (10000, n))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return float(100 * x.mean()), float(100 * lo), float(100 * hi)


def paired(x):
    mean, lo, hi = boot(x)
    return dict(mean=mean, lo=lo, hi=hi, includes_0=bool(lo <= 0.0 <= hi))  # spec 3: an endpoint exactly 0 counts as including 0


def no_clip(kind, seed):
    # pa_b_table.py l.107-115
    if kind is None:
        return "no_case_end"
    if kind == "infra_giveup":
        return "infra_missing"
    if kind == "flow_crash":
        return "crash_noclip"
    return "no_pick" if seed is None else "no_row"


def status_one(kind, mask_rejected, seed, mrow, grow, h, ruler):
    # pa_b_table.py l.118-142 (quantities + read_one): unmeasurable, gate_fail (m0.1.4 only), measure_fail, pass; a clip whose flow
    # stopped at the mask gate is mask_reject_clip (D-423 1). h = the hidden reference; ruler 'm014' or 'mind'.
    if mrow is None:
        return no_clip(kind, seed)
    phen, kq = h["phenomenon"], h["key_quantities"]
    q = mrow.get("quantities") or {}
    det = [((q.get(n) or {}).get("status") == "ok", (q.get(n) or {}).get("status") == "ok" and within(n, (q.get(n) or {}).get("value"), kq[n])) for n in PRIMARY[phen]]
    measurable, ok = all(a for a, _ in det), all(b for _, b in det)
    gate = bool((grow or {}).get("pass")) if ruler == "m014" else None
    st = "unmeasurable" if not measurable else ("gate_fail" if ruler == "m014" and not gate else ("measure_fail" if not ok else "pass"))
    return "mask_reject_clip" if mask_rejected else st


def mask_rejected(log):
    """pa_b_table.py l.48-57: any line of agent.log that, ANSI codes stripped, holds the mask-gate stop. Done on bytes: the phrase is
    ASCII without ESC or newline, so a raw hit is a stripped hit, and the ASCII regex strips UTF-8 text exactly as on str."""
    if not os.path.exists(log):
        return False
    data = open(log, "rb").read()
    if MASK in data:
        return True
    return b"\x1b" in data and MASK in ANSI.sub(b"", data)


def stats(T, SE, R):
    """One row of the table from per-task records R[t] (keys b8, b8_mind, p1, p1_mind, calls_b8). readpa.py l.249-272 with Unmeas. =
    no clip + unmeasurable + mask-rejected (its unmeas(): kind != ok, mask_rejected, unmeasurable), Calls = clips of the counted attempt
    (P1-b8 gen_calls), as Table 4's 96.0 and 6.40 and readpa.json's 287 / 5.81. SE = the 80 single-event tasks (subset) or None."""
    n = len(T)
    pass_n = sum(R[t]["b8"] == "pass" for t in T)
    un = C(R[t]["b8"] for t in T if R[t]["b8"] in UNMEAS)
    calls = sum(int(R[t]["calls_b8"]) for t in T)
    with_clip = [int(R[t]["calls_b8"]) for t in T if R[t]["calls_b8"]]
    out = dict(n=n, pass_n=int(pass_n), rate=100 * pass_n / n, unmeas_n=int(sum(un.values())), unmeas_by=dict(un), calls_sum=calls,
               calls_mean=calls / n, calls_mean_with_clip=(float(np.mean(with_clip)) if with_clip else None),
               status=dict(sorted(C(R[t]["b8"] for t in T).items())), seed0_pass_n=int(sum(R[t]["p1"] == "pass" for t in T)))
    out["cells"] = dict(pass_=hu(pass_n, n), unmeas=hu(out["unmeas_n"], n), calls=hu(calls, n, "0.01"))
    if SE is not None:
        ip = sum(R[t]["b8_mind"] == "pass" for t in SE)
        out.update(indep_n=len(SE), indep_pass_n=int(ip), indep_rate=100 * ip / len(SE), seed0_indep_pass_n=int(sum(R[t]["p1_mind"] == "pass" for t in SE)))
        out["cells"]["indep"] = hu(ip, len(SE))
    return out


# ---------------------------------------------------------------- frozen inputs: task list, swapped images, original inputs
def load_list():
    raw = open(SRC["tasks"], "rb").read()
    sha = sha16b(raw)
    check("list_sha", sha == TASKS_SHA16, sha)
    rows = [l.split() for l in raw.decode().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    good = [r for r in rows if len(r) == 5 and r[1] in SPLITS_ALL and STAGE_OF[r[1]] == r[0] and r[4] in ("recon", "t2v_k0")]
    tasks = [r[2] for r in good]
    ok = len(good) == len(rows) == 107 and len(set(tasks)) == 107 and dict(C(r[1] for r in good)) == SPLIT_N
    check("list_shape", ok, f"{len(rows)} rows, {len(good)} well-formed, {len(set(tasks))} unique")
    return {r[2]: dict(stage=r[0], split=r[1], cls=r[3], src=r[4]) for r in good}


def load_orig(LIST):
    I81, I109 = {r["task"]: r for r in jl(SRC["in81"])}, {r["task"]: r for r in jl(SRC["in109"])}
    ORIG, bad = {}, []
    for t, x in LIST.items():
        r = (I81 if x["split"] == "subset100" else I109).get(t)
        if r is None or not r.get("image_sha256") or (x["split"] != "subset100" and (r.get("split") != x["split"] or r.get("input_source") != x["src"])):
            bad.append(t)
            continue
        ORIG[t] = dict(sha=r["image_sha256"], prompt=r.get("prompt"))
    check("orig_inputs", not bad, sorted(bad)[:8])
    return ORIG, I109


def load_swap(LIST, ORIG):
    raw = open(SRC["swap"], "rb").read()
    check("swap_sha", sha16b(raw) == SWAP_SHA16, sha16b(raw))
    rows = [json.loads(l) for l in raw.decode().splitlines() if l.strip()]
    W, bad = {}, 0
    for r in rows:
        t = r.get("task")
        x = LIST.get(t)
        f = f"{SRC['swap_dir']}/{r.get('image')}"
        ok = (x is not None and t not in W and x["cls"] in ("missing_object", "too_small") and x["src"] == "recon" and r.get("split") == x["split"]
              and os.path.isfile(f) and sha256f(f) == r.get("image_sha256") and t in ORIG and r.get("image_sha256") != ORIG[t]["sha"]
              and r.get("prompt") == ORIG[t]["prompt"])
        bad += not ok
        if ok:
            W[t] = r["image_sha256"]
    check("swap_shape", not bad and len(rows) == 8 and len(W) == 8, f"{bad} bad row(s) of {len(rows)}")
    return W


# ---------------------------------------------------------------- old side (published): tables, raw reproduction, row, Ours
def rec_of(rows):
    """old or new record of one task from its two per-task table rows (pa_b_table.py l.158-166)"""
    a, b = rows["P1"], rows["P1-b8"]
    return dict(kind=b["kind"], b8=b["m014_rs"], b8_mind=b["mind_rs"], p1=a["m014_rs"], p1_mind=a["mind_rs"], calls_b8=b["gen_calls"],
                calls_p1=a["gen_calls"], mask=b["mask_rejected"], seed_b8=b["seed"], cls=b.get("crash_class"), sig=b.get("crash_sig"))


def by_task_arm(rows):
    by, dup = collections.defaultdict(dict), []
    for r in rows:
        if r.get("arm") in by[r["task"]]:
            dup.append(r["task"])
        by[r["task"]][r.get("arm")] = r
    return by, dup


def load_old(LIST, I109):
    by81, d81 = by_task_arm(jl(SRC["t81"]))
    by109, d109, root_of = collections.defaultdict(dict), [], {}
    for f in sorted(glob.glob(SRC["t109"])):
        root = os.path.basename(os.path.dirname(f))[len("table_"):]
        for r in jl(f):
            if r.get("arm") in by109[r["task"]]:
                d109.append(r["task"])
            by109[r["task"]][r.get("arm")] = r
            if root_of.setdefault(r["task"], root) != root:
                d109.append(r["task"])
    arms_ok = lambda by: all(set(v) == {"P1", "P1-b8"} for v in by.values())
    T = {"subset100": sorted(by81)}
    for s in ("unseen300", "hard76"):
        T[s] = sorted(t for t in by109 if (I109.get(t) or {}).get("split") == s)
    SE = [t for t in T["subset100"] if tag(t) != "C3"]
    ok = (not d81 and not d109 and arms_ok(by81) and arms_ok(by109) and set(by109) == set(I109) and len(T["subset100"]) == 100
          and len(SE) == IND_DEN and len(T["unseen300"]) == 300 and len(T["hard76"]) == 76)
    OLD = {t: rec_of(v) for t, v in list(by81.items()) + list(by109.items()) if set(v) == {"P1", "P1-b8"}}
    crash = {s: {t for t in T[s] if t in OLD and OLD[t]["kind"] != "ok"} for s in SPLITS_ALL}
    listed = {s: {t for t, x in LIST.items() if x["split"] == s} for s in SPLITS_ALL}
    ok = ok and all(crash[s] == listed[s] for s in SPLITS_ALL) and all(OLD[t]["kind"] == "flow_crash" and OLD[t]["cls"] == LIST[t]["cls"] for t in LIST if t in OLD)
    check("old_tables", ok, f"dup {len(d81) + len(d109)}, subset {len(T['subset100'])}/{len(SE)}, unseen {len(T['unseen300'])}, hard {len(T['hard76'])}")
    return OLD, T, SE, root_of, by81, by109


def raw_rows(root, mind):
    def grp(pats):
        d = collections.defaultdict(list)
        for p in pats:
            for f in sorted(glob.glob(f"{root}/{p}")):
                for r in jl(f):
                    d[r["video_id"]].append(r)
        return d
    M = grp(["measure/m014_rs_[0-9]*.jsonl", "measure_incr/m014_rs_incr.jsonl"])   # pa_b_table.py l.37-38
    G = grp(["measure/gate_rs_[0-9]*.jsonl"])                                        # l.39
    I = grp(["measure/mind_rs_[0-9]*.jsonl"]) if mind else {}                        # l.40
    return M, G, I


def last(d, v):
    x = d.get(v)
    return x[-1] if x else None  # pa_b_table.py l.33: the last row of a video wins


def old_raw(OLD, T, root_of, by81, by109):
    """Status rule copy against the published tables, from the old raw rows (mask flag from the table; the scan is checked apart)."""
    mism, n = C(), 0
    jobs = [(SRC["r81"], T["subset100"], True)]
    for root in sorted(set(root_of.values())):
        jobs.append((f"{SRC['r109']}/{root}", sorted(t for t, r in root_of.items() if r == root), False))
    for root, tasks, mind in jobs:
        picks = jload(f"{root}/selector/picks.json") if os.path.exists(f"{root}/selector/picks.json") else {}
        M, G, I = raw_rows(root, mind)
        for t in tasks:
            o, h = OLD[t], hid(t)
            k = picks[t]["k"] if t in picks else None
            mism["seed"] += k != o["seed_b8"]
            for arm, seed in (("p1", 0), ("b8", k)):
                v = f"{t}::seed{seed}::rs"
                st = status_one(o["kind"], o["mask"], seed, last(M, v) if seed is not None else None, last(G, v), h, "m014")
                mism[arm] += st != o[arm]
                n += 1
                if mind:
                    sti = "na_c3" if tag(t) == "C3" else status_one(o["kind"], o["mask"], seed, last(I, v) if seed is not None else None, None, h, "mind")
                    mism[arm + "_mind"] += sti != o[arm + "_mind"]
    check("old_raw", not sum(mism.values()), dict(mism))
    info(f"old raw reproduction: {n} statuses over {len(jobs)} roots")
    bad = sum(mask_rejected(f"{SRC['r81']}/cases/{t}/agent.log") != bool(by81[t]["P1-b8"]["mask_rejected"]) for t in T["subset100"])
    check("old_mask", bad == 0, f"{bad} task(s)")


TAB4_COLS = {"Verified": "verified", "Indep.": "indep", "Hard": "hard", "Unseen": "unseen", "Pass": "pass_", "Unmeas.": "unmeas", "Calls": "calls"}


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


def tab4_rows():
    """-> {'pa': {column key: cell}, 'ours': {...}}, each cell located by its column name; None if the header or a row is not as expected."""
    cols = tab4_header()
    if cols is None:
        return None
    out = {}
    for key, needle in (("pa", "& PhysAgent~\\cite{physagent} + VLM judge &"), ("ours", "& Qwen3.5-397B + Ours &")):
        lines = [l.rstrip() for l in open(SRC["tab4"]) if needle in l]
        if len(lines) != 1:
            return None
        body = lines[0][:-2] if lines[0].endswith("\\\\") else lines[0]
        cells = [re.sub(r"\\Gg?\{[^}]*\}", "", c).strip() for c in body.split("&")]
        if len(cells) != 2 + len(cols):
            return None
        out[key] = dict(zip(cols, cells[2:]))
    return out


def old_row(OLD, T, SE, TAB):
    s = stats(T["subset100"], SE, OLD)
    u, h = stats(T["unseen300"], None, OLD), stats(T["hard76"], None, OLD)
    pa = TAB["pa"]
    got = dict(pass_=s["cells"]["pass_"], indep=s["cells"]["indep"], unmeas=s["cells"]["unmeas"], calls=s["cells"]["calls"],
               unseen=u["cells"]["pass_"], hard=h["cells"]["pass_"])
    ok = all(got[k] == pa[k] for k in got)
    RP = jload(SRC["readpa"])
    for name, x in (("unseen300", u), ("hard76", h)):
        sv = RP[name]
        ok = ok and (sv["n"], sv["pass_n"], sv["unmeas_n"], sv["status"]) == (x["n"], x["pass_n"], x["unmeas_n"], x["status"]) and abs(sv["calls_mean"] - x["calls_mean"]) < 1e-9
    ok = ok and all(RP["per_task"][t]["status"] == OLD[t]["b8"] and RP["per_task"][t]["clips"] == OLD[t]["calls_b8"] for t in T["unseen300"] + T["hard76"])
    check("old_row", ok)
    return dict(subset100=s, unseen300=u, hard76=h)


def by_task_id(files):
    by = collections.defaultdict(list)
    for f in files:
        for r in jl(f):
            by[r["task_id"]].append(r)
    return by


def ours(T, SE, TAB, OLD):
    """Per-task Ours vectors (1.0 / 0.0) and their checks against the Table 4 cells; read081b's saved intervals as a pin on order and draws."""
    O, ou = {}, TAB["ours"]
    rs = jl(SRC["ours_rec"])
    rec = {r["task_id"]: float(bool(r["pass"])) for r in rs}
    ind = {t: float(bool(v["A-locked-b8"]["mind"])) for t, v in jload(SRC["ours_ind"])["per_task"].items()}
    ok = len(rs) == len(rec) == 300 and all(t in rec for t in T["subset100"]) and all(t in ind for t in SE) and sum(ind.values()) == 146
    ok = ok and hu(int(sum(rec[t] for t in T["subset100"])), 100) == ou["pass_"] and hu(int(sum(ind[t] for t in SE)), IND_DEN) == ou["indep"]
    check("ours_subset", ok)
    O["subset100"] = dict(m014={t: rec[t] for t in T["subset100"]}, mind={t: ind[t] for t in SE})
    # read081b_out.txt l.2-3: 'recon-b8/m014/rs: ... diff 87.0 [80.0, 93.0]', 'recon-b8/mind/rs: ... diff 55.0 [43.75, 66.25]'
    txt, good = open(SRC["out081"]).read(), True
    for key, L, a, ruler in (("m014", T["subset100"], O["subset100"]["m014"], "b8"), ("mind", SE, O["subset100"]["mind"], "b8_mind")):
        m = re.search(r"^recon-b8/%s/rs: n=\d+ .* diff ([-\d.]+) \[([-\d.]+), ([-\d.]+)\]$" % key, txt, re.M)
        d = paired([a[t] - (OLD[t][ruler] == "pass") for t in L])
        good = good and m is not None and [float(x) for x in m.groups()] == [round(d["mean"], 2), round(d["lo"], 2), round(d["hi"], 2)]
    check("old_diff", good)
    pt = jload(SRC["ours_unseen"])["per_task_pass"]
    order, v = pt["order"], pt["A_locked"]
    ok = len(order) == len(v) == len(set(order)) == 300 and set(order) == set(T["unseen300"]) and all(x in (0, 1) for x in v)
    O["unseen300"] = dict(m014={t: float(bool(x)) for t, x in zip(order, v)})
    ok = ok and hu(int(sum(O["unseen300"]["m014"].values())), 300) == ou["unseen"]
    check("ours_unseen", ok)
    HT = [l.strip().rsplit("/", 1)[-1].removesuffix(".json") for f in SRC["hard_tasks"] for l in open(f) if l.strip()]
    pin = lambda files: hard_pin(files, HT, T["hard76"], ou["hard"])
    r9, okb = pin(SRC["ours_hard"])
    _, okf = pin(SRC["ours_hard_fp8"])
    info(f"Hard Ours candidates: bf16 R9 (EXP-061 readout_20261104 c2sel-restricted + readout_20261105 t43hs-bf16-restricted) pinned {okb}; "
         f"FP8 R9 (e061_hard/rescore, what make_tab4_delta.py l.40-41 still reads) pinned {okf}")
    check("ours_hard", okb and not okf, None if okb else "candidates: " + " | ".join(SRC["ours_hard"]) + " ; " + " | ".join(SRC["ours_hard_fp8"]))
    O["hard76"] = dict(m014=r9 or {})
    return O


def hard_pin(files, HT, L, cell):
    """-> (vector, pinned): one row per Hard task, rate = the Table 4 cell, and R9 - bf16 R7 reproduces tab4_delta rec.hard (row 65.8,
    ref 10.5, paired mean 55.26, ci95). Both bf16 and FP8 R9 give 50 / 76; only the bf16 pair reproduces the published gain."""
    by, ref = by_task_id(files), by_task_id(SRC["ours_hard_ref"])
    if not (sorted(HT) == L and set(by) == set(L) and all(len(by[t]) == 1 for t in L) and set(ref) == set(L) and all(len(ref[t]) == 1 for t in L)):
        return None, False
    r9 = {t: float(bool(by[t][0]["pass"])) for t in L}
    a, b = np.array([r9[t] for t in HT]), np.array([float(bool(ref[t][0]["pass"])) for t in HT])  # e61_readout_bf16.py order: ALL = S36 + T40
    D = jload(SRC["tab4_delta"])["rec"]["hard"]
    d = paired(a - b)
    ok = (hu(int(a.sum()), 76) == cell == D["row"] and hu(int(b.sum()), 76) == D["ref_value"] and abs(D["paired_mean_unrounded"] - round(d["mean"], 2)) < 1e-9
          and D["ci95"] == [round(d["lo"], 1), round(d["hi"], 1)])
    return r9, ok


# ---------------------------------------------------------------- environment, guards
def needs(splits, W, LIST):
    runs, tables = [], []
    for s in splits:
        st = STAGE_OF[s]
        for R in [MAIN_OF[st]] + ([ORIG_OF[st]] if any(LIST[t]["split"] == s for t in W) else []):
            if R not in runs:
                runs.append(R)
        tables.append((s, "MAIN"))
        if any(LIST[t]["split"] == s for t in W):
            tables.append((s, "ORIG"))
    return runs, tables


def env_check(runs, tables):
    P, miss = {}, []
    for R in runs:
        P[R] = {}
        for k in ("RUN", "INPUTS", "SCORE", "SYNC"):
            v = ENV(f"E109C_{R}_{k}")
            if not v or not os.path.isdir(v):
                miss.append(f"E109C_{R}_{k}")
            P[R][k] = v
    TB = {}
    for s, rd in tables:
        v = ENV(f"E109C_TABLE_{s.upper()}_{rd}")
        if not v or not os.path.isfile(v):
            miss.append(f"E109C_TABLE_{s.upper()}_{rd}")
        TB[(s, rd)] = v
    one = {k: ENV(k) for k in ("E109C_RUN_JSON", "E109C_RULINGS")}
    miss += [k for k, v in one.items() if not v or not os.path.isfile(v)]
    if not ENV("E109C_SCORE_PKG_SHA"):
        miss.append("E109C_SCORE_PKG_SHA")
    check("env", not miss, miss)
    if miss:
        return None
    roots = [os.path.realpath(SYNTH)] if SYNTH else [os.path.realpath(r) for r in RERUN_ROOTS_REAL]
    paths = [v for R in runs for v in P[R].values()] + list(TB.values()) + [one["E109C_RUN_JSON"]]
    outside = [p for p in paths if not any(os.path.realpath(p).startswith(r + "/") for r in roots)]
    if SYNTH:
        outside += [one["E109C_RULINGS"]] if not os.path.realpath(one["E109C_RULINGS"]).startswith(os.path.realpath(SYNTH) + "/") else []
    shared = [R for R in runs for k in ("RUN", "INPUTS", "SCORE", "SYNC") if sum(os.path.realpath(P[R][k]) == os.path.realpath(P[Q][k]) for Q in runs) > 1]
    check("env_where", not outside and not shared, f"{len(outside)} path(s) outside, {len(set(shared))} run(s) sharing a dir")
    return (P, TB, one) if not outside and not shared else None


def git_clean(repo, path):
    """tracked, committed, no staged or unstaged change; -> (ok, last commit of the file)"""
    rel = os.path.relpath(path, repo)
    try:
        g = lambda *a: subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True)
        a, b, c = g("ls-files", "--error-unmatch", "--", rel), g("status", "--porcelain", "--", rel), g("diff", "--quiet", "HEAD", "--", rel)
        h = g("log", "-1", "--format=%H", "--", rel).stdout.strip()
        return a.returncode == 0 and b.returncode == 0 and not b.stdout.strip() and c.returncode == 0 and bool(h), h
    except Exception:
        return False, ""


def reader_git():
    me = os.path.realpath(os.path.abspath(__file__))
    if SYNTH:  # tests: the same check on a throwaway repo holding a byte-identical copy of this file
        cp = f"{SYNTH}/repo/read109c.py"
        if not os.path.isfile(cp) or open(cp, "rb").read() != open(me, "rb").read():
            return False, ""
        return git_clean(f"{SYNTH}/repo", cp)
    return git_clean(PV_REAL, me)


def synth_ok():
    base = os.path.realpath(OUTDIR_REAL) + "/"
    r = os.path.realpath(SYNTH)
    return r.startswith(base) and os.path.isfile(f"{r}/SYNTHETIC_FIXTURE") and "/ckpts/" not in r


# ---------------------------------------------------------------- run.json
def no_dup_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate key")
    return dict(pairs)


def run_json(path, runs):
    J = json.load(open(path), object_pairs_hook=no_dup_keys)
    B = J.get("runs") if isinstance(J, dict) else None
    blocks = {R: (B or {}).get(RUN_NAME[R]) for R in runs}
    need = ("planner_cmdline", "code_batch", "score_commit", "score_pkg_sha256", "sched_commit")
    ok = all(isinstance(b, dict) and all(k in b for k in need) for b in blocks.values())
    ok = ok and all(b["code_batch"] == CODE_BATCH and b["score_commit"] == SCORE_COMMIT and b["score_pkg_sha256"] == ENV("E109C_SCORE_PKG_SHA") for b in blocks.values())
    check("runjson", ok)
    if not all(isinstance(b, dict) for b in blocks.values()):
        return blocks
    bad = 0
    for b in blocks.values():
        cl = b.get("planner_cmdline")
        cl = [cl] if isinstance(cl, str) else cl
        if not isinstance(cl, list) or not cl or not all(isinstance(x, str) for x in cl):
            bad += 1
            continue
        for x in cl:
            tok = x.split()
            tp = [tok[i + 1] for i, w in enumerate(tok[:-1]) if w == "--tensor-parallel-size"] + [w.split("=", 1)[1] for w in tok if w.startswith("--tensor-parallel-size=")]
            bad += not (PLANNER_MODEL in tok and tp == ["8"] and not any("fp8" in w.lower() for w in tok))
    check("planner", bad == 0, f"{bad} command line(s)")
    bad = 0
    for b in blocks.values():
        c = str(b.get("sched_commit") or "")
        g = lambda *a: subprocess.run(["git", "-C", PV_REAL, *a], capture_output=True, text=True)
        ok = bool(re.fullmatch(r"[0-9a-f]{7,40}", c)) and g("rev-parse", "--verify", "--quiet", c + "^{commit}").returncode == 0
        ok = ok and g("merge-base", "--is-ancestor", SCHED_REVIEWED, c).returncode == 0
        ok = ok and g("rev-parse", f"{c}:{SCHED_FILE}").stdout.strip() == g("rev-parse", f"{SCHED_REVIEWED}:{SCHED_FILE}").stdout.strip() != ""
        bad += not ok
    check("sched", bad == 0, f"{bad} run(s)")
    return blocks


# ---------------------------------------------------------------- rerun side: structure, one run at a time
def regular_nonempty(p):
    try:
        st = os.lstat(p)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and st.st_size > 0


def sync_ok(p, t):
    """item 3: the package is a gzip stream that reads to its end (CRC and length trailer checked: walking the tar members alone
    stops at the tar end marker and accepts a bad CRC or a missing trailer); its seed members (a name equal to out/<t>/seed<k>.mp4
    or ending in /<t>/seed<k>.mp4, tools/exp109/pa109_clips.py l.38) are exactly seed0..seed7, each once, each a regular file of
    size > 0"""
    pat = re.compile(r".*/" + re.escape(t) + r"/seed(\d+)\.mp4")
    ks = []
    try:
        with gzip.open(p, "rb") as g:  # raises on a truncated stream, a bad CRC, a wrong length, or a file that is not gzip
            while g.read(1 << 20):
                pass
        with tarfile.open(p, "r:gz") as tf:
            for m in tf:  # iterating to the end reads (and for gzip decompresses) the whole package
                mm = pat.fullmatch(m.name)
                if mm:
                    if not (m.isreg() and m.size > 0):
                        return False
                    ks.append(mm.group(1))
    except Exception:
        return False
    return sorted(ks) == [str(k) for k in range(8)]


def timing(d):
    p = f"{d}/timing.jsonl"
    return jl(p) if os.path.exists(p) else []


def scan_run(R, expected, P, OLD_RULED=frozenset()):
    """Every task is classified from its own files only: cases/<t>/, cases/<t>__try<k>/, void/<t>/<n>/. OLD_RULED: {(R, task)} ruled
    old; such a task with no case_end.json but >= 1 void dir is read as 'nocase' (kind None, held) instead of stopping run_present."""
    run = P["RUN"]
    names = sorted(os.listdir(f"{run}/cases")) if os.path.isdir(f"{run}/cases") else []
    tries, stray = collections.defaultdict(list), []
    for nm in names:
        m = TRY_RE.match(nm)
        if m and m.group(1) in expected:
            tries[m.group(1)].append(nm)
        elif nm not in expected or not os.path.isdir(f"{run}/cases/{nm}"):
            stray.append(nm)
    vnames = sorted(os.listdir(f"{run}/void")) if os.path.isdir(f"{run}/void") else []
    stray += [f"void/{v}" for v in vnames if v not in expected or not os.path.isdir(f"{run}/void/{v}")]
    check("run_stray", not stray, stray[:8], R)
    # D-656 add. 12: after a planner outage the runner moves the voids and infra_giveup case dirs made inside the outage window to
    # <run>/void_outage/<UTC>/ (beside cases/ and void/; never stray). They do not count toward a task's 3 voids and are not read here.
    vo = f"{run}/void_outage"
    vdirs = sorted(d for d in os.listdir(vo) if os.path.isdir(f"{vo}/{d}")) if os.path.isdir(vo) else []
    OUTAGE[R] = dict(entries=sum(len(os.listdir(f"{vo}/{d}")) for d in vdirs), dirs=vdirs)
    info(f"[{R}] void_outage (D-656 补记 12): {OUTAGE[R]['entries']} entr{'y' if OUTAGE[R]['entries'] == 1 else 'ies'} under {vdirs or 'no dir'}; not counted as voids, excluded from the cost totals")
    missing = sorted(t for t in expected if not os.path.isfile(f"{run}/cases/{t}/case_end.json"))
    nocase = {t for t in missing if (R, t) in OLD_RULED and os.path.isdir(f"{run}/void/{t}") and os.listdir(f"{run}/void/{t}")}
    missing = [t for t in missing if t not in nocase]
    check("run_present", not missing, missing[:8], R)
    INFO, bad = {}, C()
    for t in sorted(expected):
        if t in missing:
            continue
        x = dict(t=t)
        if t in nocase:
            x.update(kind=None, rc=None, clips=None, attempt=None, tries=None, voids=None, nocase=True)
        else:
            e = guarded(f"{R} case_end", jload, f"{run}/cases/{t}/case_end.json")
            if not isinstance(e, dict):
                bad["case_end"] += 1
                continue
            x.update(kind=e.get("kind"), rc=e.get("rc"), clips=e.get("clips"), attempt=e.get("attempt"), tries=e.get("tries"), voids=e.get("voids"))
            bad["case_end"] += not (e.get("task") == t and x["kind"] in ("ok", "flow_crash", "infra_giveup"))
        ks = sorted(int(TRY_RE.match(nm).group(2)) for nm in tries[t])
        x["n_try"] = len(ks)
        tk, tt = [], []
        for k in ks:
            te = guarded(f"{R} try case_end", jload, f"{run}/cases/{t}__try{k}/case_end.json") if os.path.isfile(f"{run}/cases/{t}__try{k}/case_end.json") else None
            tk.append(isinstance(te, dict) and te.get("kind") == "flow_crash" and te.get("attempt") == k and te.get("task") == t)
            tt += timing(f"{run}/cases/{t}__try{k}")
        bad["try_dirs"] += not (ks == list(range(1, len(ks) + 1)) and len(ks) <= 2 and all(tk))
        isint = lambda v: isinstance(v, int) and not isinstance(v, bool)
        bad["attempt"] += not (t in nocase or (isint(x["attempt"]) and 1 <= x["attempt"] <= 3 and x["attempt"] == len(ks) + 1 and x["tries"] == x["attempt"]))
        bad["crash_final"] += x["kind"] == "flow_crash" and x["attempt"] != 3
        bad["clips"] += (x["kind"] == "ok" and x["clips"] != 8) or (x["kind"] == "flow_crash" and x["clips"] != 0)
        bad["agent_log"] += x["kind"] == "ok" and not regular_nonempty(f"{run}/cases/{t}/agent.log")
        vd = f"{run}/void/{t}"
        vs = sorted(os.listdir(vd)) if os.path.isdir(vd) else []
        whys, vt, vok = [], [], all(v.isdigit() and os.path.isdir(f"{vd}/{v}") for v in vs)
        if vok:
            nums = sorted(int(v) for v in vs)
            vok = nums == list(range(1, len(nums) + 1))
            for v in vs:
                w = guarded(f"{R} why.json", jload, f"{vd}/{v}/why.json") if os.path.isfile(f"{vd}/{v}/why.json") else None
                vok = vok and isinstance(w, dict) and w.get("task") == t and w.get("n") == int(v)
                whys.append(w if isinstance(w, dict) else {})
                vt += timing(f"{vd}/{v}")
        x["void_n"] = len(vs)
        bad["voids"] += not (vok and (x["voids"] == len(vs) or t in nocase))
        bad["giveup_voids"] += x["kind"] == "infra_giveup" and not (isint(x["voids"]) and x["voids"] >= 3)
        x["held"] = t in nocase or x["kind"] == "infra_giveup" or (isint(x["voids"]) and x["voids"] >= 3) or len(vs) >= 3
        x["timing"], x["try_timing"], x["void_timing"], x["whys"] = timing(f"{run}/cases/{t}"), tt, vt, whys
        INFO[t] = x
    for cid in ("case_end", "try_dirs", "attempt", "crash_final", "clips", "agent_log", "voids", "giveup_voids"):
        check(cid, bad[cid] == 0, f"{bad[cid]} task(s)", R)
    k = C(x["kind"] for x in INFO.values() if not x.get("nocase"))
    info(f"[{R}] {len(INFO) - len(nocase & set(INFO))} tasks with a case end; kinds {dict(sorted(k.items()))}; __try dirs {sum(x['n_try'] for x in INFO.values())}; "
         f"void dirs {sum(x['void_n'] for x in INFO.values())}; held {sum(x['held'] for x in INFO.values())}")
    if nocase:
        info(f"[{R}] no case_end.json, >= 1 void dir, ruled old: {sorted(nocase)}")
    return INFO


def check_inputs(R, expected, P, ORIG, W, LIST):
    rows = jl(f"{P['INPUTS']}/inputs.jsonl")
    ts = [r.get("task") for r in rows]
    ok = set(ts) == set(expected) and len(ts) == len(set(ts))
    shas = {}
    for t in expected:
        f = os.path.join(P["INPUTS"], f"{t}.png")
        shas[t] = sha256f(f) if os.path.isfile(f) else None
    for r in rows:
        t = r.get("task")
        if t in expected:
            ok = ok and r.get("prompt") == ORIG[t]["prompt"] and ("image_sha256" not in r or r["image_sha256"] == shas[t])
    want = {t: (W[t] if (R in ("A", "B") and t in W) else ORIG[t]["sha"]) for t in expected}
    bad_img = sum(shas[t] != want[t] for t in expected)
    check("inputs", ok, None, R)
    check("image", bad_img == 0, f"{bad_img} task(s)", R)
    if R == "B":
        six = [t for t in expected if LIST[t]["src"] == "t2v_k0" and LIST[t]["cls"] in ("missing_object", "too_small")]
        info(f"[B] the {len(six)} T2V-first-frame tasks of the two swap classes kept their original image: {all(shas[t] == ORIG[t]['sha'] for t in six)}")


def check_scores(R, expected, P, INFO):
    stage = STAGE_RUN[R]
    sz = sum(x["kind"] == "ok" and not sync_ok(f"{P['SYNC']}/{t}.tgz", t) for t, x in INFO.items())
    check("sync", sz == 0, f"{sz} task(s)", R)
    pf = f"{P['SCORE']}/selector/picks.json"
    picks = guarded(f"{R} picks.json", lambda: json.load(open(pf), object_pairs_hook=no_dup_keys)) if os.path.isfile(pf) else {}
    picks = picks if isinstance(picks, dict) else {}
    isint = lambda v: isinstance(v, int) and not isinstance(v, bool)
    bad = sum(t not in expected for t in picks)
    for t, x in INFO.items():
        p = picks.get(t)
        if x["kind"] == "ok":
            bad += not (isinstance(p, dict) and isint(p.get("k")) and 0 <= p["k"] <= 7 and p.get("n") == 8)
        else:
            bad += p is not None
    need_file = any(x["kind"] == "ok" for x in INFO.values())  # a run whose tasks all crashed has nothing to pick from
    check("pick", bad == 0 and (os.path.isfile(pf) or not need_file), f"{bad} task(s)", R)
    M, G, I = raw_rows(P["SCORE"], stage == "A")
    rows_bad, foreign, vers_bad, extra = 0, set(), C(), 0
    for kind, D in (("m014", M), ("gate", G), ("mind", I)):
        for v, rs in D.items():
            t = v.split("::")[0]
            if t not in expected:
                foreign.add(t)
                continue
            vers_bad[kind] += sum(any(r.get(k) != val for k, val in VERS[kind].items()) for r in rs)
    for t, x in INFO.items():
        mine = {v for D in (M, G, I) for v in D if v.split("::")[0] == t}
        if x["kind"] != "ok":
            rows_bad += bool(mine)
            continue
        p = picks.get(t) or {}
        need = {f"{t}::seed{s}::rs" for s in {0, p.get("k")}}
        extra += len(mine - need)
        for v in need:
            for kind, D, key in (("m014", M, "quantities"), ("gate", G, "pass"), ("mind", I, "quantities")):
                if kind == "mind" and (stage != "A" or tag(t) == "C3"):
                    continue
                rs = D.get(v) or []
                rows_bad += not (rs and len({json.dumps(r.get(key), sort_keys=True) for r in rs}) == 1)
    check("rows", rows_bad == 0 and not foreign, f"{rows_bad} clip(s) short, repeated with differing content, or rows without a clip; foreign tasks {sorted(foreign)[:8]}", R)
    check("versions", not sum(vers_bad.values()), dict(vers_bad), R)
    info(f"[{R}] score rows: m0.1.4 {sum(len(v) for v in M.values())}, gate {sum(len(v) for v in G.values())}, m-ind {sum(len(v) for v in I.values())}; "
         f"rows of other seeds {extra}")
    return picks, M, G, I


def check_table(s, rd, path, R, expected, split_tasks, INFO, picks, cache):
    if path not in cache:
        cache[path] = guarded(f"{s}/{rd} table", lambda: by_task_arm(jl(path)))
    if cache[path] is None:
        return None
    by, dup = cache[path]
    ok = not dup and all(t in expected for t in by) and all(set(v) <= {"P1", "P1-b8"} for v in by.values())
    nbad = 0
    for t in split_tasks:
        v, x = by.get(t, {}), INFO.get(t)
        if x is not None and x.get("nocase"):  # ruled old, no case_end.json: the runner's table has no row to agree with
            continue
        if set(v) != {"P1", "P1-b8"} or x is None:
            nbad += 1
            continue
        a, b = v["P1"], v["P1-b8"]
        k = (picks.get(t) or {}).get("k")
        good = all(r.get("kind") == x["kind"] and r.get("tries") == x["attempt"] for r in (a, b))
        good = good and b.get("gen_calls") == x["clips"] and a.get("gen_calls") == (1 if x["clips"] else 0) and a.get("seed") == 0 and b.get("seed") == k
        good = good and (b.get("code_batch") == CODE_BATCH if x["kind"] in ("ok", "flow_crash") else b.get("code_batch") in (CODE_BATCH, None))
        nbad += not good
    check("table", ok and nbad == 0, f"{nbad} task(s){'' if ok else ', foreign or repeated rows'}", f"{s}/{rd}")
    return {t: by[t] for t in split_tasks if t in by}


def parse_rulings(path):
    """-> (verdicts, refs, malformed lines, repeated keys); no check, no stop"""
    out, refs, bad, dup = {}, {}, 0, []
    for l in open(path):
        l = l.split("#", 1)[0].strip()
        if not l:
            continue
        f = l.split()
        if len(f) != 4 or f[0] not in RUNS or f[2] not in ("read", "infra", "method", "old") or not re.fullmatch(r"D-\d+(?:\+\d+)?", f[3]):
            bad += 1
            continue
        if (f[0], f[1]) in out:
            dup.append(f"{f[0]} {f[1]}")
        out[(f[0], f[1])], refs[(f[0], f[1])] = f[2], f[3]
    return out, refs, bad, dup


def load_rulings(path):
    """-> ({(R, task): verdict}, {(R, task): ref}); a line is '<R> <task> <verdict> <ref>', ref D-<n> or D-<n>+<m> (addendum m)"""
    out, refs, bad, dup = parse_rulings(path)
    check("rulings", not bad and not dup, f"{bad} malformed line(s); repeated {dup[:8]}")
    return out, refs


def old_tasks(path):
    """{(R, task)} ruled old, parsed silently (scan_run needs it before the rulings are checked); a rulings file that cannot be
    read or has a repeated key gives none for that key, and load_rulings stops on it later"""
    try:
        out, _, _, dup = parse_rulings(path)
    except Exception:
        return set()
    return {k for k, v in out.items() if v == "old" and f"{k[0]} {k[1]}" not in dup}


def decision_entries(text):
    r"""ref -> list of entry texts. An entry runs from its header to the line before the next header: '## D-<n> ' starts D-<n>, a
    line holding '**D-<n> 补记 <m>（' starts D-<n>+<m>; any line starting with '## D-' or matching '^\s*- \*\*D-\d+ 补记 \d+（' ends
    the entry before it."""
    hm, ha, end = re.compile(r"^## (D-\d+) "), re.compile(r"\*\*(D-\d+) 补记 (\d+)（"), re.compile(r"^(?:## D-|\s*- \*\*D-\d+ 补记 \d+（)")
    E, cur = collections.defaultdict(list), None
    for line in text.splitlines():
        m, a = hm.match(line), ha.search(line)
        if m or a:
            E[m.group(1) if m else f"{a.group(1)}+{a.group(2)}"].append([line])
            cur = E[m.group(1) if m else f"{a.group(1)}+{a.group(2)}"][-1]
        elif end.match(line):
            cur = None
        elif cur is not None:
            cur.append(line)
    return {k: ["\n".join(x) for x in v] for k, v in E.items()}


def rulings_provenance(path, RUL, REFS):
    """item 4: (a) the rulings file is tracked, committed, unmodified (git_clean; PV repo, or <SYNTH>/repo in tests); (b) every line's
    ref names an entry of the committed decision log (HEAD:docs/DECISIONS.md; tests HEAD:DECISIONS.md of <SYNTH>/repo) and the task
    id occurs inside it. Stops in a real read, information in a dry run (as the reader's own git check)."""
    repo, rel = (f"{SYNTH}/repo", "DECISIONS.md") if SYNTH else (PV_REAL, "docs/DECISIONS.md")
    rr, rp = os.path.realpath(repo), os.path.realpath(path)
    gok, gh = git_clean(rr, rp) if rp.startswith(rr + "/") else (False, "")
    r = subprocess.run(["git", "-C", rr, "show", f"HEAD:{rel}"], capture_output=True, text=True)
    E = decision_entries(r.stdout) if r.returncode == 0 else {}
    bad = sorted(f"{R} {t} {REFS[(R, t)]}" for (R, t) in RUL if not any(t in e for e in E.get(REFS[(R, t)], [])))
    dupe = sorted({REFS[k] for k in RUL if len(E.get(REFS[k], [])) > 1})
    if DRY:
        info(f"rulings file tracked, committed, unmodified: {gok}; last commit {gh or '-'} (a real read stops if not)")
        info(f"ruling refs not found with their task in the committed decision log: {bad or 'none'}; refs with more than one entry: {dupe or 'none'}")
    else:
        check("rulings_git", gok, f"{path} in {rr}")
        check("ruling_ref", not bad, bad[:8])
        if dupe:
            info(f"refs with more than one entry in the decision log (the task was found in one of them): {dupe}")
    return gh


def apply_rulings(RUL, INFOS, LIST=None, splits=None):
    held = sorted((R, t) for R, I in INFOS.items() for t, x in I.items() if x["held"])
    if held:
        info("held for research's per-task ruling (voids >= 3 or infra_giveup; n4 2, n6): " + ", ".join(f"{R} {t} (void dirs {INFOS[R][t]['void_n']})" for R, t in held))
    check("ruling_missing", all(k in RUL for k in held), [f"{R} {t}" for R, t in held if (R, t) not in RUL][:8])
    check("ruling_not_held", all(k in held for k in RUL if k[0] in INFOS), [f"{R} {t}" for R, t in RUL if R in INFOS and (R, t) not in held][:8])
    old_ok = lambda R, t: (INFOS[R][t]["kind"] == "infra_giveup" or bool(INFOS[R][t].get("nocase"))) and (LIST is None or (t in LIST and LIST[t]["split"] in splits))
    inv = sum(1 for (R, t), v in RUL.items() if (R, t) in held and ((v == "read" and INFOS[R][t]["kind"] == "infra_giveup") or (v == "method" and INFOS[R][t]["kind"] != "infra_giveup")
                                                                       or (v == "old" and not old_ok(R, t))))
    check("ruling_invalid", inv == 0, f"{inv} ruling(s)")
    check("ruling_infra", not any(v == "infra" for k, v in RUL.items() if k in held), f"{sum(v == 'infra' for k, v in RUL.items() if k in held)} task(s)")
    check("ruling_method", not any(v == "method" and INFOS[k[0]][k[1]]["kind"] == "infra_giveup" for k, v in RUL.items() if k in held), "spec 3 has no Calls rule for it")
    kept = sorted((R, t) for (R, t), v in RUL.items() if v == "old" and (R, t) in held)
    if kept:
        info("ruled old (the rerun gave no usable result; the task keeps its old EXP-109 row): " + ", ".join(f"{R} {t}" for R, t in kept))


# ---------------------------------------------------------------- real read only
def new_records(R, tasks, P, INFO, picks, M, G, I, TBL):
    """status of each task's counted attempt from its own score rows (copied rule), compared with the runner's table"""
    out, mism, bad = {}, 0, 0
    for t in tasks:
        x, h = INFO[t], hid(t)
        k = (picks.get(t) or {}).get("k") if x["kind"] == "ok" else None
        mk = x["kind"] == "ok" and mask_rejected(f"{P['RUN']}/cases/{t}/agent.log")
        r = dict(kind=x["kind"], attempt=x["attempt"], calls_b8=x["clips"], calls_p1=1 if x["clips"] else 0, mask=mk, pick=k)
        for arm, seed in (("b8", k), ("p1", 0)):  # pa_b_table.py l.158: P1 is seed 0, P1-b8 the selector's pick
            v = f"{t}::seed{seed}::rs"
            r[arm] = status_one(x["kind"], mk, seed, last(M, v) if seed is not None else None, last(G, v), h, "m014")
            if STAGE_RUN[R] == "A":
                r[arm + "_mind"] = "na_c3" if tag(t) == "C3" else status_one(x["kind"], mk, seed, last(I, v) if seed is not None else None, None, h, "mind")
            else:
                r[arm + "_mind"] = None
        tb = TBL[t]
        mism += (tb["P1-b8"]["m014_rs"], tb["P1"]["m014_rs"]) != (r["b8"], r["p1"])
        if STAGE_RUN[R] == "A":
            mism += (tb["P1-b8"]["mind_rs"], tb["P1"]["mind_rs"]) != (r["b8_mind"], r["p1_mind"])
        bad += r["b8"] not in READ_ST or r["p1"] not in READ_ST
        r["cls"], r["sig"] = tb["P1-b8"].get("crash_class"), tb["P1-b8"].get("crash_sig")
        out[t] = r
    check("reconcile", mism == 0, f"{mism} task(s)", R)
    check("status_set", bad == 0, f"{bad} task(s)", R)
    return out


def cost(tasks, INFO):
    rows = [r for t in tasks for r in INFO[t]["timing"] + INFO[t]["try_timing"] + INFO[t]["void_timing"]]
    flow = [r for r in rows if r.get("step") == "flow"]
    gen = [r for r in rows if re.fullmatch(r"gen_seed\d+", str(r.get("step")))]
    whys = [w for t in tasks for w in INFO[t]["whys"]]
    return dict(planning_flows=len(flow), planning_s=float(sum(r.get("s") or 0 for r in flow)), generator_calls_total=len(gen),
                generator_s=float(sum(r.get("s") or 0 for r in gen)), generator_calls_counted=int(sum(INFO[t]["clips"] or 0 for t in tasks if INFO[t]["kind"] == "ok")),
                voided_attempts=sum(INFO[t]["void_n"] for t in tasks), backfill_marks=sum(w.get("kind") == "backfill_failed_mark_only" for w in whys),
                void_why=dict(C(re.sub(r"rc=-?\d+", "rc=*", str(w.get("why")))[:80] for w in whys)))


def planner_metrics(run):
    p = f"{run}/planner_metrics.jsonl"
    if not os.path.exists(p):
        return None
    xs = [float((r.get("stop") or 0) + (r.get("length") or 0)) for r in jl(p)]
    inc = sum((b - a) if b >= a else b for a, b in zip(xs, xs[1:]))  # a counter reset (planner restart) restarts from 0
    return dict(samples=len(xs), finished_requests=inc, note="vLLM counters sampled by this scheduler; run-level, includes any other run on the same planner")


def attempts(tasks, NR):
    crashed, resolved = C(), C()
    for t in tasks:
        r = NR[t]
        for k in range(1, 4):
            if k < r["attempt"] or (r["kind"] == "flow_crash" and k == r["attempt"]):
                crashed[k] += 1
                resolved[k] += 1
            elif r["kind"] == "ok" and k == r["attempt"]:
                resolved[k] += 1
    return {k: dict(crashed=crashed[k], reached=resolved[k], share=(crashed[k] / resolved[k] if resolved[k] else None)) for k in (1, 2, 3)}


def read(splits, LIST, W, OLD, T, SE, OROW, OURS, INFOS, PICKS, ROWS, TBLS, P, J, RUL, REFS, outp):
    me = sha16b(open(os.path.abspath(__file__), "rb").read())
    commit = reader_git()[1]
    NEW = {}
    OLDK = {k for k, v in RUL.items() if v == "old"}  # ruled old: no new record; the task keeps its old row (main and contrast)
    READ_ENTERED[0] = True  # from here on every failure keeps the lock files: this split's one read is spent
    for s in splits:  # all statuses first; a reconcile stop prints nothing outcome-related
        st = STAGE_OF[s]
        L = sorted(t for t in LIST if LIST[t]["split"] == s)
        Ws = sorted(t for t in W if LIST[t]["split"] == s)
        Ln = [t for t in L if (MAIN_OF[st], t) not in OLDK]
        Wn = [t for t in Ws if (ORIG_OF[st], t) not in OLDK]
        NEW[(s, "MAIN")] = new_records(MAIN_OF[st], Ln, P[MAIN_OF[st]], INFOS[MAIN_OF[st]], PICKS[MAIN_OF[st]], *ROWS[MAIN_OF[st]], TBLS[(s, "MAIN")])
        if Ws:
            NEW[(s, "ORIG")] = new_records(ORIG_OF[st], Wn, P[ORIG_OF[st]], INFOS[ORIG_OF[st]], PICKS[ORIG_OF[st]], *ROWS[ORIG_OF[st]], TBLS[(s, "ORIG")])
    if STOPS:
        return False
    for s in splits:
        st = STAGE_OF[s]
        Rm, Ro = MAIN_OF[st], ORIG_OF[st]
        Ts, SEs = T[s], (SE if s == "subset100" else None)
        L = sorted(t for t in LIST if LIST[t]["split"] == s)
        Ws = sorted(t for t in W if LIST[t]["split"] == s)
        NM, NO = NEW[(s, "MAIN")], NEW.get((s, "ORIG"), {})
        main = {t: (NM[t] if t in NM else OLD[t]) for t in Ts}
        contrast = {t: (NO[t] if t in NO else OLD[t] if (Ro, t) in OLDK else main[t]) for t in Ts}
        res = dict(split=s, synthetic=bool(SYNTH), utc=time.strftime("%FT%TZ", time.gmtime()), reader_sha16=me, reader_commit=commit,
                   task_list_sha16=TASKS_SHA16, swap_sha16=SWAP_SHA16, denominators=dict(n=DEN[s], indep=IND_DEN if s == "subset100" else None),
                   rerun_tasks=L, swapped_tasks=Ws, rulings={f"{R} {t}": dict(verdict=v, ref=REFS[(R, t)]) for (R, t), v in RUL.items() if R in (Rm, Ro)},
                   rulings_file=dict(path=ENV("E109C_RULINGS"), sha16=sha16b(open(ENV("E109C_RULINGS"), "rb").read())),
                   inputs={R: dict(P[R], run_json=dict((J or {}).get(R) or {})) for R in (Rm, Ro) if R in P},
                   tables={rd: dict(path=ENV(f"E109C_TABLE_{s.upper()}_{rd}"), sha16=sha16b(open(ENV(f"E109C_TABLE_{s.upper()}_{rd}"), "rb").read()))
                           for rd in (("MAIN", "ORIG") if Ws else ("MAIN",))},
                   ours_source={"subset100": [SRC["ours_rec"], SRC["ours_ind"] + " A-locked-b8"], "unseen300": [SRC["ours_unseen"] + " per_task_pass A_locked"],
                                "hard76": SRC["ours_hard"] + ["bf16 R9"]}[s])
        rows = {"old": OROW[s], "main": stats(Ts, SEs, main), "contrast": stats(Ts, SEs, contrast)}
        ou = OURS[s]
        for k, R_ in (("old", OLD), ("main", main), ("contrast", contrast)):
            rows[k]["ours_rate"] = 100 * float(np.mean([ou["m014"][t] for t in Ts]))
            rows[k]["diff_pass"] = paired([ou["m014"][t] - (R_[t]["b8"] == "pass") for t in Ts])
            if SEs:
                rows[k]["ours_indep_rate"] = 100 * float(np.mean([ou["mind"][t] for t in SEs]))
                rows[k]["diff_indep"] = paired([ou["mind"][t] - (R_[t]["b8_mind"] == "pass") for t in SEs])
        res["rows"] = rows
        res["contrast_equals_main"] = not Ws
        rep = {}
        for rd, NR, R, KL in (("main", NM, Rm, L), ("contrast", NO, Ro, Ws)):
            kept = sorted(t for t in KL if (R, t) in OLDK)
            if not NR and not kept:
                continue
            tasks = sorted(NR)
            I = INFOS[R]
            rep[rd] = dict(
                terminal=dict(C(f"{NR[t]['kind']}@{NR[t]['attempt']}" for t in tasks)),
                attempts=attempts(tasks, NR),
                rescued_at={k: sum(NR[t]["kind"] == "ok" and NR[t]["attempt"] == k for t in tasks) for k in (1, 2, 3)},
                never=sum(NR[t]["kind"] == "flow_crash" for t in tasks),
                by_class={c: dict(n=len(Lc), ok_at={k: sum(NR[t]["kind"] == "ok" and NR[t]["attempt"] == k for t in Lc) for k in (1, 2, 3)},
                                  crash3=sum(NR[t]["kind"] == "flow_crash" for t in Lc), pass_n=sum(NR[t]["b8"] == "pass" for t in Lc),
                                  status=dict(C(NR[t]["b8"] for t in Lc)))
                          for c in sorted({LIST[t]["cls"] for t in tasks}) for Lc in [[t for t in tasks if LIST[t]["cls"] == c]]},
                no_clip=[dict(task=t, attempts=NR[t]["attempt"], crash_class=NR[t]["cls"], crash_sig=NR[t]["sig"]) for t in tasks if NR[t]["kind"] != "ok"],
                cost=dict(cost(sorted(tasks + kept), I), excludes_void_outage=OUTAGE.get(R, {}).get("entries", 0), void_outage_dirs=OUTAGE.get(R, {}).get("dirs", [])),
                planner_metrics=planner_metrics(P[R]["RUN"]),
                code={k: ((J or {}).get(R) or {}).get(k) for k in ("code_batch", "sched_commit", "score_commit", "score_pkg_sha256")},
                held_ruled_read=[t for t in tasks if I[t]["held"]],
                kept_old=kept,
                per_task={t: dict(kind=NR[t]["kind"], attempt=NR[t]["attempt"], voids=I[t]["void_n"], status=NR[t]["b8"], indep=NR[t]["b8_mind"],
                                  seed0=NR[t]["p1"], calls=NR[t]["calls_b8"], mask_rejected=NR[t]["mask"]) for t in tasks})
        res["rerun"] = rep
        if Ws:
            res["swapped"] = dict(note="descriptive only: the planner has no seed, every attempt is a new draw (n4 3)",
                                  per_task={t: dict(main=dict(kind=NM[t]["kind"], attempt=NM[t]["attempt"], status=NM[t]["b8"]) if t in NM else dict(kept_old=True, status=main[t]["b8"]),
                                                    contrast=dict(kind=NO[t]["kind"], attempt=NO[t]["attempt"], status=NO[t]["b8"]) if t in NO else dict(kept_old=True, status=contrast[t]["b8"])) for t in Ws},
                                  with_clip=dict(main=sum(NM[t]["kind"] == "ok" for t in Ws if t in NM), contrast=sum(NO[t]["kind"] == "ok" for t in Ws if t in NO)),
                                  pass_n=dict(main=sum(main[t]["b8"] == "pass" for t in Ws), contrast=sum(contrast[t]["b8"] == "pass" for t in Ws)))
        res["table4"] = {("Unseen" if s == "unseen300" else "Hard" if s == "hard76" else "Pass/Indep./Unmeas./Calls"): rows["main"]["cells"]}
        res["per_task_merged"] = {t: dict(source="rerun" if t in NM else "old", main=main[t]["b8"], contrast=contrast[t]["b8"],
                                          main_indep=main[t]["b8_mind"] if SEs else None, main_seed0=main[t]["p1"]) for t in Ts}
        write_json(outp[s], res)
        show(res)
        print(f"  wrote {outp[s]}", flush=True)
    return True


def fmt_d(d):
    return f"{d['mean']:+.2f} pp (95% {d['lo']:+.2f} to {d['hi']:+.2f}, {'includes 0' if d['includes_0'] else 'excludes 0'})"


def show(res):
    s = res["split"]
    print(f"\n== {s}: PhysAgent + VLM judge, {len(res['rerun_tasks'])} rerun tasks merged task by task into the old row (spec 3), denominator {res['denominators']['n']}"
          + (f", Indep. {IND_DEN}" if res["denominators"]["indep"] else ""), flush=True)
    for k in ("old", "main", "contrast"):
        r = res["rows"][k]
        line = f"  {k:8s} Pass {r['pass_n']}/{r['n']} = {r['cells']['pass_']}"
        if "indep_n" in r:
            line += f" | Indep. {r['indep_pass_n']}/{r['indep_n']} = {r['cells']['indep']}"
        line += f" | Unmeas. {r['unmeas_n']}/{r['n']} = {r['cells']['unmeas']} {r['unmeas_by']} | Calls {r['cells']['calls']} | seed 0 only: Pass {r['seed0_pass_n']}/{r['n']}"
        if "indep_n" in r:
            line += f", Indep. {r['seed0_indep_pass_n']}/{r['indep_n']}"
        print(line)
        print(f"           Ours minus PhysAgent, task-paired: Pass (Ours {r['ours_rate']:.2f}%) {fmt_d(r['diff_pass'])}"
              + (f"; Indep. (Ours {r['ours_indep_rate']:.2f}%) {fmt_d(r['diff_indep'])}" if "diff_indep" in r else ""))
    print(f"  Table 4 ({'MAIN reading, n4 3'}): {res['table4']}" + ("; contrast = main (no swapped task in this split)" if res["contrast_equals_main"] else ""))
    for rd, x in res["rerun"].items():
        print(f"  [{rd}] terminal (kind@attempt) {x['terminal']}; rescued at attempt {x['rescued_at']}, never {x['never']}")
        print(f"  [{rd}] crashed / reached per attempt " + ", ".join(f"{k}: {v['crashed']}/{v['reached']}" for k, v in x["attempts"].items()))
        for c, v in x["by_class"].items():
            print(f"  [{rd}]   {c:15s} n {v['n']:3d} ok@1/2/3 {v['ok_at'][1]}/{v['ok_at'][2]}/{v['ok_at'][3]} crash x3 {v['crash3']} pass {v['pass_n']} {v['status']}")
        nc = collections.defaultdict(list)
        for z in x["no_clip"]:
            nc[str(z["crash_class"])].append(z["task"])
        print(f"  [{rd}] still without a clip after 3 attempts, by the counted attempt's crash class (signatures in the json): "
              + ("; ".join(f"{c} {len(v)}: {' '.join(v)}" for c, v in sorted(nc.items())) or "none"))
        print(f"  [{rd}] cost: {x['cost']}; planner {x['planner_metrics']}")
        print(f"  [{rd}] planning and generator totals exclude the {x['cost']['excludes_void_outage']} attempt(s) set aside in void_outage/ "
              f"{x['cost']['void_outage_dirs']} (D-656 补记 12; run-level count)")
        print(f"  [{rd}] code: {x['code']}; held tasks ruled read: {x['held_ruled_read']}")
        if x["kept_old"]:
            print(f"  [{rd}] tasks kept old (ruled old: no usable rerun result; the old EXP-109 row stands unchanged): {x['kept_old']}")
    if "swapped" in res:
        sw = res["swapped"]
        print(f"  swapped tasks, main vs contrast ({sw['note']}): with a clip {sw['with_clip']}, pass {sw['pass_n']}")
        for t, v in sw["per_task"].items():
            print(f"    {t:16s} main {v['main']}  contrast {v['contrast']}")


def write_json(path, obj):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- main
def make_markers(paths):
    """(c) one marker per split, O_CREAT | O_EXCL: of two concurrent reads only one gets past. -> (made, the path refused or None);
    on a refusal the markers made so far are removed again."""
    made = []
    for p in paths:
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            for q in made:
                os.remove(q)
            return [], p
        os.write(fd, f"pid {os.getpid()} {time.strftime('%FT%TZ', time.gmtime())} reader {sha256f(os.path.abspath(__file__))[:16]}\n".encode())
        os.close(fd)
        made.append(p)
    return made, None


def main():
    if DRY_RAW not in (None, "1"):
        print(f"refusing: E109C_DRY must be unset (real read) or 1 (dry), got {DRY_RAW!r}")
        return 2
    raw = ENV("E109C_SPLITS")
    splits = [x.strip() for x in (raw or "").split(",") if x.strip()]
    if not raw or not splits or any(x not in SPLITS_ALL for x in splits) or len(splits) != len(set(splits)):
        print(f"refusing: E109C_SPLITS must name each of {','.join(SPLITS_ALL)} at most once (got {raw!r})")
        return 2
    splits = [x for x in SPLITS_ALL if x in splits]
    if SYNTH:
        if not synth_ok():
            print("refusing: E109C_SYNTHETIC_ROOT must be a fixture dir (with SYNTHETIC_FIXTURE) under " + OUTDIR_REAL)
            return 2
        print(f"#### SYNTHETIC ROOT {SYNTH}: rerun inputs and outputs are test data ####")
    outdir = f"{SYNTH}/out" if SYNTH else OUTDIR_REAL
    outp = {s: f"{outdir}/read109c_{s}.json" for s in splits}
    lockp = {s: f"{outdir}/read109c_{s}.lock" for s in splits}
    print(f"== EXP-109c readout ({'DRY: structure only, no PhysAgent outcome evaluated, nothing written' if DRY else 'REAL READ'}); splits {splits}", flush=True)
    me = sha256f(os.path.abspath(__file__))
    if not DRY:  # (a)-(c), before any rerun input is opened
        here = os.path.realpath(os.path.abspath(__file__))
        if here != os.path.realpath(CANON):
            print(f"refusing: a real read runs only from {CANON}, not {here}")
            return 2
        ok, h = reader_git()
        print(f"  [reader] sha256 {me}; git: tracked, committed, unmodified: {ok}; last commit {h or '-'}", flush=True)
        if not ok:
            print("refusing: read109c.py must be tracked, committed and unmodified before the read (spec 3)")
            return 2
        ex = [p for s in splits for p in (outp[s], lockp[s]) if os.path.exists(p)]
        if ex:
            print(f"refusing: {ex} exist(s); each split is read once (spec 3)")
            return 2
    else:
        ok, h = reader_git()
        print(f"  [reader] sha256 {me}; git (information in a dry run): tracked, committed, unmodified: {ok}; last commit {h or '-'}", flush=True)
    LIST = guarded("task list", load_list)
    OR = guarded("original inputs", load_orig, LIST) if LIST else None
    ORIG, I109 = OR if OR else (None, None)
    W = guarded("inputs_new.jsonl", load_swap, LIST, ORIG) if ORIG else None
    if STOPS or W is None:
        print("\nSTOPPED before the environment check: " + ", ".join(STOPS))
        return 1
    runs, tables = needs(splits, W, LIST)
    E = env_check(runs, tables)
    if E is None:
        print("\nSTOPPED: " + ", ".join(STOPS))
        return 1
    P, TB, one = E
    made = []
    if not DRY:
        made, refused = make_markers([lockp[s] for s in splits])
        if refused:
            print(f"refusing: {refused} was created by another read")
            return 2
    done = False
    try:
        done = body(splits, LIST, ORIG, I109, W, runs, tables, P, TB, one, outp)
    except Exception as e:  # type only: a traceback can echo row content
        print(f"\nSTOPPED during the read ({type(e).__name__}; message withheld)")
        if made:
            print(spent(splits, made) if READ_ENTERED[0] else f"  lock files kept: {made}")
        return 1
    if not done:
        print(f"\nSTOPPED: {len(STOPS)} check(s) failed; nothing outcome-related printed{'' if DRY else ' or written'}:")
        for x in STOPS:
            print("  -", x)
        if made and READ_ENTERED[0]:
            print(spent(splits, made))
        else:  # a structure stop: nothing was read, the locks go
            for p in made:
                os.remove(p)
        return 1
    if DRY:
        print("\nDRY: all checks passed; no PhysAgent outcome evaluated or printed, nothing written.")
    return 0


def spent(splits, made):
    return (f"  the one read of {', '.join(splits)} is spent (spec 3): lock files kept {made}; "
            "reading again needs a DECISIONS entry and removing them by hand")


def body(splits, LIST, ORIG, I109, W, runs, tables, P, TB, one, outp):
    TAB = guarded("Table 4", tab4_rows)
    check("tab4", TAB is not None)
    O = guarded("old tables", load_old, LIST, I109)
    OROW = OURS = None
    if O and TAB:
        OLD, T, SE, root_of, by81, by109 = O
        guarded("old raw rows", old_raw, OLD, T, root_of, by81, by109)
        OROW = guarded("old row", old_row, OLD, T, SE, TAB)
        OURS = guarded("Ours", ours, T, SE, TAB, OLD)
    J = guarded("run.json", run_json, one["E109C_RUN_JSON"], runs)
    # cross-run: whatever main runs are given (A, B) hold no case dir of the other stage's tasks
    stage_tasks = {st: {t for t in LIST if LIST[t]["stage"] == st} for st in ("A", "B")}
    cross = []
    for R in ("A", "B"):
        d = ENV(f"E109C_{R}_RUN")
        if d and os.path.isdir(f"{d}/cases"):
            other = stage_tasks["B" if R == "A" else "A"]
            cross += [nm for nm in os.listdir(f"{d}/cases") if TRY_RE.sub(r"\1", nm) in other]
    check("cross_run", not cross, sorted(cross)[:8])
    INFOS, PICKS, ROWS, TBLS, cache = {}, {}, {}, {}, {}
    OLD_RULED = old_tasks(one["E109C_RULINGS"])  # verdict old only; load_rulings below does the real checks
    for R in runs:
        st = STAGE_RUN[R]
        expected = stage_tasks[st] if R in ("A", "B") else {t for t in W if LIST[t]["stage"] == st}
        INFOS[R] = guarded(f"{R} cases", scan_run, R, expected, P[R], OLD_RULED) or {}
        guarded(f"{R} inputs", check_inputs, R, expected, P[R], ORIG, W, LIST)
        sc = guarded(f"{R} scores", check_scores, R, expected, P[R], INFOS[R])
        PICKS[R], ROWS[R] = (sc[0], sc[1:]) if sc else ({}, ({}, {}, {}))
    for s, rd in tables:
        R = MAIN_OF[STAGE_OF[s]] if rd == "MAIN" else ORIG_OF[STAGE_OF[s]]
        st = STAGE_OF[s]
        expected = stage_tasks[st] if rd == "MAIN" else {t for t in W if LIST[t]["stage"] == st}
        split_tasks = sorted(t for t in expected if LIST[t]["split"] == s)
        TBLS[(s, rd)] = check_table(s, rd, TB[(s, rd)], R, expected, split_tasks, INFOS[R], PICKS[R], cache) or {}
    LR = guarded("rulings", load_rulings, one["E109C_RULINGS"])
    RUL, REFS = LR if LR else (None, {})
    if RUL is not None:
        guarded("rulings", apply_rulings, RUL, INFOS, LIST, splits)
        guarded("rulings provenance", rulings_provenance, one["E109C_RULINGS"], RUL, REFS)
    if STOPS or DRY:
        return not STOPS
    return read(splits, LIST, W, OLD, T, SE, OROW, OURS, INFOS, PICKS, ROWS, TBLS, P, J, RUL, REFS, outp)


if __name__ == "__main__":
    try:
        rc = main()
    except Exception as e:  # type only: a traceback can echo row content
        print(f"\nSTOPPED ({type(e).__name__}; message withheld)")
        rc = 1
    sys.exit(rc)
