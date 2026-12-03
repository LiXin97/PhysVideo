#!/usr/bin/env python3
"""SYNTHETIC TEST DATA ONLY: tests for read109b.py (EXP-109b readout), drafted 2026-11-10 with it, revised after the Codex review.
Builds fake inputs under a fresh temp dir named E109B_SYNTHETIC_*, runs the reader with E109B_SYNTHETIC_ROOT pointing there
(every old source, the Ours sources and the output dir are then fake; the reader flags its output synthetic), and checks:
  A  a clean merge whose numbers are checkable by hand (EXPECT below), with the Ours paired difference on every split
  B  every stop: each case = the clean fixture with one change; the reader must exit as stated, print the named line, write no json
  C  dry mode: exit 0, no json, no VideoCoCo pass count or rate, byte-identical output for two fixtures differing only in outcomes,
     no pass / fail evaluation (a status mismatch passes dry and stops the real read), exceptions by type only
  D  the single-read guard: refusal to re-read, lock file, two concurrent reads, canonical path, the git gate; E109B_SPLITS;
     the "endpoint exactly 0 includes 0" rule
Nothing real is read except the pass-rule library (srm), and one guarded case that runs the real reader against the real tree
only while read109b.py is uncommitted (it must stop at the git gate before opening anything).
usage: python3 -I test109b.py [--keep]
"""
import collections, hashlib, importlib.util, json, os, re, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
READER = f"{HERE}/read109b.py"
PV_REAL = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
sys.dont_write_bytecode = True  # importing read109b below must not leave a __pycache__ in this dir
sys.path.insert(0, PV_REAL + "")
from srm.tolerance import within  # noqa: E402

SPL = ("subset100", "unseen300", "hard76")
LISTED = {"subset100": ["P1-test-0001", "P2-test-0001", "P3-test-0001"],
          "unseen300": ["P1-test3-0001", "P2-test3-0001", "P3-test3-0001", "P4-test3-0001"],
          "hard76": ["C2-sel-0001", "C2-sel-0002"]}
ALL_LISTED = [t for s in SPL for t in LISTED[s]]
G_REF, G_IN, G_OUT = 9.81, 9.81, 30.0  # synthetic hidden g_eff (phenomenon freefall, PRIMARY = ['g_eff']); measured inside / outside tolerance
assert within("g_eff", G_IN, G_REF) and not within("g_eff", G_OUT, G_REF)
DEFAULT_RULED = "error:KeyError=method"  # the clean fixture has one unlisted KeyError task, ruled as the method's own failure

T100 = [f"P{f}-test-{i:04d}" for f in range(1, 6) for i in range(1, 17)] + [f"C3-test-{i:04d}" for i in range(1, 21)]
T300 = [f"{fam}-test3-{i:04d}" for fam in ("P1", "P2", "P3", "P4", "P5", "C3") for i in range(1, 51)]
T76 = [f"C2-sel-{i:04d}" for i in range(1, 41)] + [f"C2-t43hs-{i:04d}" for i in range(1, 37)]
num = lambda t: int(t[-4:])
# synthetic Table 4: the header row shaped as in paper/tables/main_results.tex (column order of D-661) and the Ours row, both built
# from column names so that a test can reorder the columns or change one named cell
TAB4_ORDER = ("Verified", "Indep.", "Hard", "Unseen", "Pass", "Unmeas.", "Calls")
TAB4_OLD_ORDER = ("Unseen", "Hard", "Verified", "Pass", "Indep.", "Unmeas.", "Calls")  # the order before D-661
OURS_CELLS = {"Verified": "54.0", "Indep.": "50.0", "Hard": "50.0", "Unseen": "50.0", "Pass": "50.0", "Unmeas.": "1.0", "Calls": "2.87"}


def tab4_hdr(order=TAB4_ORDER):
    head = lambda n: n if n == "Calls" else n + ("\\ " if n.endswith(".") else " ") + ("$\\downarrow$" if n == "Unmeas." else "$\\uparrow$")
    return ("% SYNTHETIC Table 4 header\n  \\begin{tabular}{@{}l l r r r r r r r}\n    & Method & " + " & ".join("\\multicolumn{1}{c}{%s}" % head(n) for n in order)
            + " \\\\% synthetic comment & with an ampersand\n    \\MainCompactBody\n")


def ours_row(order=TAB4_ORDER, cells=None, drop=None):
    c = dict(OURS_CELLS, **(cells or {}))
    return ("    \\ourrow \\cellcolor{white}\\multirow{-4}[0]{*}{\\rotlab{100-task\\\\subset}} & Qwen3.5-397B + Ours & "
            + " & ".join(c[n] + ("" if n in ("Unmeas.", "Calls") else "\\G{}") for n in order if n != drop) + " \\\\")


def tab4_write(root, **kw):  # (re)write the Ours row of the synthetic Table 4 body
    with open(f"{root}/PV/paper/tables/gen/main_compact.tex", "w") as f:
        f.write(ours_row(**kw) + "\n")


def hdr_write(root, order):
    with open(f"{root}/PV/paper/tables/main_results.tex", "w") as f:
        f.write(tab4_hdr(order))


# ---------------------------------------------------------------- independent copies of the old readers' arithmetic (expected values)
def boot_ref(x):  # readvc.py l.226-232
    x = np.asarray(x, float); rng = np.random.default_rng(0); n = len(x)
    m = x[rng.integers(0, n, (10000, n))].mean(1); lo, hi = np.percentile(m, [2.5, 97.5])
    return float(100 * x.mean()), float(100 * lo), float(100 * hi)


def boot078(x):  # read078_v1.py l.23-26 (rounded; python floats so the list prints like the saved line)
    x = np.asarray(x, float); rng = np.random.default_rng(0); n = len(x)
    m = x[rng.integers(0, n, (10000, n))].mean(1)
    return round(float(100 * x.mean()), 1), [round(float(100 * v), 1) for v in np.percentile(m, [2.5, 97.5])]


def block_ref(L, st):  # readvc.py l.235-250 output shape
    x = [st[t] == "pass" for t in L]; p, lo, hi = boot_ref(x)
    n_un = sum(st[t].startswith("draft_fail") or st[t] == "unmeasurable" for t in L)
    n_clip = sum(not st[t].startswith("draft_fail") for t in L)
    return dict(n=len(L), pass_n=int(sum(x)), rate=p, lo=lo, hi=hi, unmeas_n=n_un, unmeas=100 * n_un / len(L), unmeas_cat={},
                calls_mean=n_clip / len(L), status=dict(collections.Counter(st[t] for t in L)))


# ---------------------------------------------------------------- fixture
def w(p, obj=None, text=None, rows=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        if rows is not None:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        elif text is not None:
            f.write(text)
        else:
            json.dump(obj, f, indent=1)


def pt_row(t, m_st, i_st=None, reason=None):  # tools/exp078/v1_score.py row shape
    if m_st.startswith("draft_fail"):
        return dict(task=t, phenomenon="freefall", delivered=False, v1_fail_reason=reason or m_st.split(":", 1)[1], m014_pass=False, mind_pass=False,
                    measurable=False, gate=None, m014_status=m_st, mind_status=m_st, redo16=False, _synthetic=True)
    i_st = i_st or m_st
    return dict(task=t, phenomenon="freefall", delivered=True, v1_fail_reason=None, m014_pass=m_st == "pass", measurable=m_st != "unmeasurable",
                gate=m_st != "gate_fail", within_m014=m_st == "pass", mind_pass=i_st == "pass", mind_measurable=i_st != "unmeasurable",
                has_meas_row=True, has_gate_row=True, has_mind_row=True, m014_status=m_st, mind_status=i_st, redo16=False, _synthetic=True)


def llm(step):
    return dict(step=step, wall_s=5.0, prompt_tokens=100, completion_tokens=50, finish="stop")


def timing(t, n_runs, drafts, cap=False):  # 109b wrapper timing.json shape (l.125-195)
    calls = [llm("A_plan"), llm("B_implement")]
    for k in range(n_runs):
        last = k == n_runs - 1
        ok = drafts and last
        calls.append(dict(step=f"C_run{k}", wall_s=10.0, rc=0 if ok else 1, frames=121 if ok else 0, stdout_tail="synthetic"))
        if not last:
            calls.append(llm(f"C_repair{k}"))
    if drafts:
        calls.append(llm("D_check"))
    calls.append(llm("E_edit_prompt"))
    tm = dict(task=t, calls=calls, wall_s_total=100.0 + 10 * n_runs, _synthetic=True)
    tm["llm_wall_s"] = sum(c["wall_s"] for c in calls if "prompt_tokens" in c)
    if cap:
        tm["run_failed"] = ""
    return tm


ERR = dict(json="JSONDecodeError('Expecting value: line 1 column 1 (char 0)')",
           tout="TimeoutExpired(['taskset', '-c', '32,33,34', '/usr/bin/python3', '/tmp/srm/e109b/run/{t}/script.py', '/tmp/srm/e109b/run/{t}/frames'], 3600)",
           tout_rep="TimeoutExpired(['taskset', '-c', '32,33,34', '/usr/bin/python3', '/tmp/srm/e109b/run/{t}/script_repair.py', '/tmp/srm/e109b/run/{t}/frames_repair'], 3600)",
           url="URLError(ConnectionRefusedError(111, 'Connection refused'))",
           key="KeyError('physical_state')",
           http5="<HTTPError 503: 'Service Unavailable'>", http4="<HTTPError 400: 'Bad Request'>",
           oserr="OSError(28, 'No space left on device')")

# rerun plan per listed task: (kind, n_runs, A-outcome, B-outcome). B differs from A only in outcomes (pass vs measure_fail).
RERUN = {
    "P1-test-0001": ("clip", 1, "pass", "measure_fail"),
    "P2-test-0001": ("clip", 2, "unmeasurable", "unmeasurable"),
    "P3-test-0001": ("cap", 9, None, None),
    "P1-test3-0001": ("clip", 3, "pass", "measure_fail"),   # also carries a stale error.json from an earlier attempt
    "P2-test3-0001": ("clip", 1, "gate_fail", "gate_fail"),
    "P3-test3-0001": ("err:json", 0, None, None),
    "P4-test3-0001": ("err:tout", 0, None, None),
    "C2-sel-0001": ("clip", 4, "measure_fail", "measure_fail"),
    "C2-sel-0002": ("err:key", 0, None, None),
}
VOID_ROWS = [dict(task="C2-sel-0001", split="hard76", attempt=1, **{"class": "planner_endpoint"}, gen_calls=0, log="logs/C2-sel-0001_a1.log"),
             dict(task="P2-test3-0001", split="unseen300", attempt=1, **{"class": "gen_oom"}, gen_calls=2, log="logs/P2-test3-0001_a1.log"),
             dict(task="P2-test3-0001", split="unseen300", attempt=2, **{"class": "taskset_fatal"}, gen_calls=0, log="logs/P2-test3-0001_a2.log")]


def old100(variant):
    m, i = {}, {}
    for t in T100:
        if t in LISTED["subset100"]:
            m[t] = i[t] = "draft_fail:draft_frames<100"
        elif t.startswith("C3"):
            m[t] = i[t] = "unmeasurable"
        else:
            m[t] = "pass" if t.startswith("P4") and num(t) <= 10 and not (variant == "B" and num(t) == 10) else "measure_fail"
            i[t] = "pass" if t.startswith("P4") and num(t) <= 8 else "measure_fail"
    return m, i


def oldvc(variant):
    st = {}
    for t in T300:
        if t in LISTED["unseen300"]:
            st[t] = "draft_fail:draft_frames<100"
        elif t.startswith("P5") and num(t) <= 30 and not (variant == "B" and num(t) == 30):
            st[t] = "pass"
        elif t.startswith("C3"):
            st[t] = "unmeasurable"
        else:
            st[t] = "measure_fail"
    for t in T76:
        if t in LISTED["hard76"]:
            st[t] = "draft_fail:draft_frames<100"
        elif t.startswith("C2-t43hs") and num(t) <= 5 and not (variant == "B" and num(t) == 5):
            st[t] = "pass"
        elif t.startswith("C2-t43hs") and num(t) <= 15:
            st[t] = "unmeasurable"
        else:
            st[t] = "measure_fail"
    return st


def build(root, variant="A"):
    PV, CK = f"{root}/PV", f"{root}/CK"
    w(f"{root}/README_SYNTHETIC.txt", text="SYNTHETIC test fixture for read109b.py (test109b.py). Not real data.\n")
    lst = "# SYNTHETIC EXP-109b task list (test109b.py)\n# columns: split task\n" + "".join(f"{s} {t}\n" for s in SPL for t in LISTED[s])
    w(f"{PV}/exp/queue/EXP-109b_tasks.txt", text=lst)
    w(f"{root}/EXPECTED_TASKS_SHA16", text=hashlib.sha256(lst.encode()).hexdigest()[:16])
    # subset100 old: per_task_v1b + Ours (EXP-032) + read078_v1's saved MAIN line
    m, i = old100(variant)
    w(f"{CK}/EXP-078/v1score/per_task_v1b.jsonl", rows=[pt_row(t, m[t], i[t]) for t in T100])
    T = sorted(T100); SE = [t for t in T if not t.startswith("C3")]
    rec = {t: k < 50 for k, t in enumerate(T)}
    w(f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl", rows=[dict(task_id=t, **{"pass": rec[t]}, _synthetic=True) for t in T]
      + [dict(task_id=f"F0-filler-{k:04d}", **{"pass": False}, _synthetic=True) for k in range(200)])
    ind = {t: k < 40 for k, t in enumerate(SE)}
    ind.update({f"F0-filler-{k:04d}": k < 106 for k in range(116)})  # read078_v1.py asserts 146 true in this source
    w(f"{PV}/exp/results/EXP-032/mind_006c_v2/per_task_b16_b4_b8_vlm_b8.json", {"_synthetic": True, "per_task": {t: {"A-locked-b8": {"mind": v}} for t, v in ind.items()}})
    rm = np.array([rec[t] for t in T], float); vm = np.array([m[t] == "pass" for t in T], float)
    ri = np.array([ind[t] for t in SE], float); vi = np.array([i[t] == "pass" for t in SE], float)
    (dm, cm), (di, ci) = boot078(rm - vm), boot078(ri - vi)
    w(f"{PV}/readouts/readouts/e078/read078_v1_out.txt", text=(
        "SYNTHETIC read078_v1_out.txt\n"
        f"MAIN v1b, no draft = fail: m0.1.4 n={len(T)} Recon {100*rm.mean():.1f} V1 {100*vm.mean():.1f} diff {dm} {cm} | m-ind n={len(SE)} Recon {100*ri.mean():.1f} V1 {100*vi.mean():.1f} diff {di} {ci} | line MET\n"
        f"SENS v1a, 26 no draft = fail: m0.1.4 n=100 Recon 1.0 V1 2.0 diff 3.0 [4.0, 5.0] | m-ind n=80 Recon 1.0 V1 2.0 diff 3.0 [4.0, 5.0] | line MET\n"))
    # unseen300 / hard76 old: readvc.json + inputs.jsonl
    st = oldvc(variant)
    w(f"{CK}/EXP-109/physagent/inputs/inputs.jsonl", rows=[dict(task=t, split=s, _synthetic=True) for s, L in (("unseen300", T300), ("hard76", T76)) for t in L])
    PTvc = {t: dict(status=st[t], source=None if st[t].startswith("draft_fail") else "r2", skip=None) for t in T300 + T76}
    w(f"{PV}/readouts/readouts/e109/readvc.json", {"unseen300": block_ref(sorted(T300), st), "hard76": block_ref(sorted(T76), st),
                                                               "per_task": PTvc, "_synthetic": True})
    # Ours on Unseen / Hard and the Table 4 source (all 50.0; Hard ref = bf16 R7 10.5)
    U = sorted(T300)
    w(f"{PV}/exp/results/EXP-052/readout_052.json", {"_synthetic": True, "per_task_pass": {"order": U, "A_locked": [int(k < 150) for k in range(300)], "sim_only": [0] * 300}})
    H = sorted(T76)
    r9 = {t: k < 38 for k, t in enumerate(H)}; r7 = {t: k < 8 for k, t in enumerate(H)}
    E61 = f"{PV}/exp/results/EXP-061"
    for name, vec in (("restricted", r9), ("sim_only", r7)):
        w(f"{E61}/readout_20261104/scores/c2sel-{name}.jsonl", rows=[dict(task_id=t, **{"pass": vec[t]}, _synthetic=True) for t in H if t.startswith("C2-sel")])
        w(f"{E61}/readout_20261105/scores/t43hs-bf16-{name}.jsonl", rows=[dict(task_id=t, **{"pass": vec[t]}, _synthetic=True) for t in H if t.startswith("C2-t43hs")])
    w(f"{PV}/readouts/readouts/tab4_delta/tab4_delta.json", {"_synthetic": True, "rec": {"hard": {"row": "50.0", "ref_value": "10.5", "paired_mean_unrounded": round(100 * 30 / 76, 2)}}})
    w(f"{PV}/paper/tables/gen/main_compact.tex", text="% SYNTHETIC Table 4 body\n\\gdef\\MainCompactBody{%\n     & VideoCoCo & 9.9\\G{} & 9.9\\G{} \\\\\n" + ours_row() + "\n}\n")
    w(f"{PV}/paper/tables/main_results.tex", text=tab4_hdr())
    # old score rows (only their versions are read)
    for d in (f"{CK}/EXP-078/v1score/scores", f"{CK}/EXP-078/v1redo_score/scores", f"{CK}/EXP-109/score/first/scores", f"{CK}/EXP-109/score/r2/scores"):
        w(f"{d}/meas_0.jsonl", rows=[dict(video_id="P4-test-0001", measure_version="m0.1.4", quantities={}, _synthetic=True)])
        w(f"{d}/gate_0.jsonl", rows=[dict(video_id="P4-test-0001", gate_version="g0.1", **{"pass": True}, _synthetic=True)])
        w(f"{d}/mind_0.jsonl", rows=[dict(video_id="P4-test-0001", measure_version="m-ind-v1.1", commit="f00ba03", quantities={}, _synthetic=True)])
    for t in ALL_LISTED:
        w(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json", {"phenomenon": "freefall", "key_quantities": {"g_eff": G_REF}, "_synthetic": True})
    # the rerun: per-task tables, score rows, one shared run dir (spec 6), the void list
    run = f"{root}/rerun/run"
    for s in SPL:
        pts, meas, gate, mind = [], [], [], []
        for t in LISTED[s]:
            kind, n_runs, oa, ob = RERUN[t]
            out = oa if variant == "A" else ob
            d = f"{run}/{t}"
            os.makedirs(d, exist_ok=True)
            if kind == "clip":
                for f in ("plan.json", "script.py", "edit_prompt.txt", "video.mp4", "omniweaving_v1.mp4"):
                    w(f"{d}/{f}", text="synthetic\n")
                w(f"{d}/timing.json", timing(t, n_runs, True))
                pts.append(pt_row(t, out))
                ok = out != "unmeasurable"
                g = G_IN if out in ("pass", "gate_fail") else G_OUT
                q = {"g_eff": {"status": "ok", "value": g}} if ok else {"g_eff": {"status": "fail", "reason": "track_lost"}}
                meas.append(dict(video_id=t, task_id=t, measure_version="m0.1.4", phenomenon="freefall", quantities=q, _synthetic=True))
                gate.append(dict(video_id=t, gate_version="g0.1", **{"pass": out != "gate_fail"}, _synthetic=True))
                mind.append(dict(video_id=t, task=t, measure_version="m-ind-v1.1", commit="f00ba03", quantities=q, _synthetic=True))
            elif kind == "cap":
                for f in ("plan.json", "script.py", "edit_prompt.txt"):
                    w(f"{d}/{f}", text="synthetic\n")
                w(f"{d}/timing.json", timing(t, 9, False, cap=True))
                w(f"{d}/gen_skip.json", {"reason": "draft_frames<100", "frames": 0})
                pts.append(pt_row(t, "draft_fail:draft_frames<100"))
            else:
                e = kind.split(":")[1]
                if e != "json":
                    w(f"{d}/plan.json", text="synthetic\n")
                if e == "tout":
                    w(f"{d}/script.py", text="synthetic\n")
                w(f"{d}/error.json", dict({"task": t, "error": ERR[e].format(t=t), "utc": "2026-11-10T00:00:00Z"}, **({"stage": "A_plan", "reasks": 2} if e == "json" else {})))
                pts.append(pt_row(t, "draft_fail:no output"))
        w(f"{root}/rerun/pt_{s}.jsonl", rows=pts)
        sd = f"{root}/rerun/score_{s}"
        w(f"{sd}/meas_0.jsonl", rows=meas); w(f"{sd}/gate_0.jsonl", rows=gate); w(f"{sd}/mind_0.jsonl", rows=mind)
    w(f"{run}/P1-test3-0001/error.json", {"task": "P1-test3-0001", "error": ERR["url"], "utc": "2026-11-09T23:00:00Z"})
    w(f"{root}/rerun/void.jsonl", rows=VOID_ROWS)
    for r in VOID_ROWS:
        w(f"{root}/rerun/{r['log']}", text="synthetic voided-attempt log\n")
    os.makedirs(f"{root}/out", exist_ok=True)
    repin(root)
    return root


def pin_files(root):  # the same keys and paths as read109b.py PIN_FILES, under the synthetic root
    PV, CK, E61 = f"{root}/PV", f"{root}/CK", f"{root}/PV/exp/results/EXP-061"
    return dict(ours_rec=f"{CK}/EXP-032/e32-test-restricted-b8/scores.jsonl", ours_ind=f"{PV}/exp/results/EXP-032/mind_006c_v2/per_task_b16_b4_b8_vlm_b8.json",
                ours_unseen=f"{PV}/exp/results/EXP-052/readout_052.json", ours_hard_c2=f"{E61}/readout_20261104/scores/c2sel-restricted.jsonl",
                ours_hard_t43=f"{E61}/readout_20261105/scores/t43hs-bf16-restricted.jsonl", ours_hard_ref_c2=f"{E61}/readout_20261104/scores/c2sel-sim_only.jsonl",
                ours_hard_ref_t43=f"{E61}/readout_20261105/scores/t43hs-bf16-sim_only.jsonl", v1b=f"{CK}/EXP-078/v1score/per_task_v1b.jsonl",
                out078=f"{PV}/readouts/readouts/e078/read078_v1_out.txt", readvc=f"{PV}/readouts/readouts/e109/readvc.json",
                inputs=f"{CK}/EXP-109/physagent/inputs/inputs.jsonl")


def repin(root):  # the synthetic pins = the fixture files as they are now
    w(f"{root}/EXPECTED_SHA256.json", {k: hashlib.sha256(open(p, "rb").read()).hexdigest() for k, p in pin_files(root).items()})


# ---------------------------------------------------------------- running the reader
def env_for(root, dry=False, ruled=DEFAULT_RULED, extra=None, drop=()):
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"), "LANG": "C.UTF-8", "E109B_SYNTHETIC_ROOT": root,
           "E109B_VOID": f"{root}/rerun/void.jsonl"}
    if ruled is not None:
        env["E109B_RULED"] = ruled
    for s in SPL:
        S = s.upper()
        env[f"E109B_PT_{S}"], env[f"E109B_SCORE_{S}"], env[f"E109B_RUN_{S}"] = f"{root}/rerun/pt_{s}.jsonl", f"{root}/rerun/score_{s}", f"{root}/rerun/run"
    if dry:
        env["E109B_DRY"] = "1"
    env.update(extra or {})
    for k in drop:
        env.pop(k, None)
    return env


def run(root, reader=READER, **kw):
    p = subprocess.run([sys.executable, "-I", reader], env=env_for(root, **kw), capture_output=True, text=True, timeout=900)
    return p.returncode, p.stdout + p.stderr


def jsons(root):
    return sorted(f for f in os.listdir(f"{root}/out") if f.endswith(".json"))


LEAK = [r"%", r"\bpass\w*\s*[=:]\s*\d", r"\brate\b", r"\bUnmeas\.", r"\bCalls\b", r"\bIndep\.", r"Ours minus", r"Pass \d",
        r"\b(?:10\.0|11\.0|11\.25|0\.97|0\.99|39\.0|38\.75|40\.0|10\.33|39\.67|43\.42)\b"]


def leaks(out):  # lines of the Ours check carry published Ours numbers on purpose; everything else must be free of outcomes
    body = "\n".join(l for l in out.splitlines() if "[ours/" not in l)
    return [p for p in LEAK if re.search(p, body)]


RESULTS = []


def record(name, ok, note=""):
    RESULTS.append((name, bool(ok), note))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({note})" if note and not ok else ""))


def close(a, b):
    return abs(a - b) < 1e-9


# ---------------------------------------------------------------- mutations for the stop cases (each on a fresh clean fixture)
def edit_rows(p, fn):
    rows = [json.loads(l) for l in open(p) if l.strip()]
    w(p, rows=fn(rows))


def edit_json(p, fn):
    o = json.load(open(p)); fn(o); w(p, o)


def m_ver(root, split, kind, key, val, task):
    edit_rows(f"{root}/rerun/score_{split}/{kind}_0.jsonl", lambda rr: [dict(r, **{key: val}) if r["video_id"] == task else r for r in rr])


def m_clip_no_draft(root):
    edit_json(f"{root}/rerun/run/P2-test3-0001/timing.json", lambda o: o["calls"].__setitem__(2, dict(o["calls"][2], rc=1, frames=0)))


def m_cap_8(root):
    w(f"{root}/rerun/run/P3-test-0001/timing.json", timing("P3-test-0001", 8, False, cap=True))


def m_cap_100(root):  # nine failed runs, but the last one left 121 frames and there is no clip
    tm = timing("P3-test-0001", 9, False, cap=True)
    k = max(i for i, c in enumerate(tm["calls"]) if c["step"] == "C_run8")
    tm["calls"][k] = dict(tm["calls"][k], frames=121)
    w(f"{root}/rerun/run/P3-test-0001/timing.json", tm)


def m_clipx(root):  # clip P2-test3-0001 drafted by a 9th run that wrote 121 frames but exited rc=1 (wrapper l.153-154, 170)
    tm = timing("P2-test3-0001", 9, False, cap=True)
    k = max(i for i, c in enumerate(tm["calls"]) if c["step"] == "C_run8")
    tm["calls"][k] = dict(tm["calls"][k], frames=121)
    tm["calls"].insert(k + 1, llm("D_check"))
    w(f"{root}/rerun/run/P2-test3-0001/timing.json", tm)


def m_err(task, key, extra_files=(), drop_files=(), fields=None):
    def f(root):
        d = f"{root}/rerun/run/{task}"
        w(f"{d}/error.json", dict({"task": task, "error": ERR[key].format(t=task)}, **(fields or {})))
        for x in extra_files:
            w(f"{d}/{x}", text="synthetic\n")
        for x in drop_files:
            os.remove(f"{d}/{x}")
    return f


def m_void(fn):
    return lambda root: edit_rows(f"{root}/rerun/void.jsonl", fn)


def m_secret(root):
    with open(f"{root}/rerun/pt_hard76.jsonl", "a") as f:
        f.write('{"task": "C2-sel-0003", "SECRET_ROW_CONTENT": \n')


S, RL = "STOP ", DEFAULT_RULED
STOP_CASES = [
    # (name, mutation(root) or None, run kwargs, expected substrings, expected exit code)
    ("4: listed task missing from the rerun table", lambda r: edit_rows(f"{r}/rerun/pt_unseen300.jsonl", lambda rr: [x for x in rr if x["task"] != "P1-test3-0001"]), {},
     [S + "[unseen300/rerun] every listed task is in the rerun table", "P1-test3-0001"], 1),
    ("4: listed task present twice", lambda r: edit_rows(f"{r}/rerun/pt_hard76.jsonl", lambda rr: rr + [rr[0]]), {},
     [S + "[hard76/rerun] no listed task in the rerun table twice", "C2-sel-0001"], 1),
    ("4: rerun row for a task not in the list", lambda r: edit_rows(f"{r}/rerun/pt_unseen300.jsonl", lambda rr: rr + [dict(rr[0], task="P1-test3-0002")]), {},
     [S + "[unseen300/rerun] no rerun row for a task not in this split's list", "P1-test3-0002"], 1),
    ("4: clip without a measurement row", lambda r: edit_rows(f"{r}/rerun/score_subset100/meas_0.jsonl", lambda rr: [x for x in rr if x["video_id"] != "P1-test-0001"]), {},
     [S + "[subset100/rerun] meas: exactly one row per rerun task with a clip (spec 3) : 1 task(s)"], 1),
    ("4: clip with two gate rows", lambda r: edit_rows(f"{r}/rerun/score_unseen300/gate_0.jsonl", lambda rr: rr + [x for x in rr if x["video_id"] == "P2-test3-0001"]), {},
     [S + "[unseen300/rerun] gate: exactly one row per rerun task with a clip (spec 3) : 1 task(s)"], 1),
    ("4: clip without an m-ind row (subset100)", lambda r: edit_rows(f"{r}/rerun/score_subset100/mind_0.jsonl", lambda rr: [x for x in rr if x["video_id"] != "P2-test-0001"]), {},
     [S + "[subset100/rerun] mind: exactly one row per rerun task with a clip"], 1),
    ("4: measurer version differs from the old rows", lambda r: m_ver(r, "unseen300", "meas", "measure_version", "m0.1.5", "P1-test3-0001"), {},
     [S + "[unseen300/rerun] meas: every row carries the old rows' version ('m0.1.4',) : 1 row(s)"], 1),
    ("4: gate version differs from the old rows", lambda r: m_ver(r, "hard76", "gate", "gate_version", "g0.2", "C2-sel-0001"), {},
     [S + "[hard76/rerun] gate: every row carries the old rows' version"], 1),
    ("4: m-ind commit differs from the old rows", lambda r: m_ver(r, "subset100", "mind", "commit", "deadbee", "P2-test-0001"), {},
     [S + "[subset100/rerun] mind: every row carries the old rows' version"], 1),
    ("4: old rows carry another version", lambda r: edit_rows(f"{r}/CK/EXP-109/score/r2/scores/gate_0.jsonl", lambda rr: [dict(x, gate_version="g0.2") for x in rr]), {},
     [S + "[unseen300/old] old gate rows (2 files) all carry the spec version"], 1),
    ("4: listed task without a terminal state", lambda r: os.remove(f"{r}/rerun/run/P3-test3-0001/error.json"), {},
     [S + "[unseen300/rerun] every listed task has a terminal state", ": 1 task(s)"], 1),
    ("5: unlisted error type not ruled -> listed by type with counts", None, dict(ruled=""),
     ["UNRULED type 'error:KeyError': 1 task(s)", S + "[hard76/rerun] every type outside the listed classes is ruled"], 1),
    ("5: ruled-infra task present as a final row", None, dict(ruled="error:KeyError=infra"),
     [S + "[hard76/rerun] no infra task (listed or ruled) present as a final row", "{'error:KeyError': 1}"], 1),
    ("5: listed infra (planner endpoint unreachable) present as a final row", m_err("C2-sel-0002", "url"), {},
     [S + "[hard76/rerun] no infra task (listed or ruled) present as a final row", "{'error:URLError': 1}"], 1),
    ("5: HTTP 503 is listed infra", m_err("C2-sel-0002", "http5"), {}, [S + "[hard76/rerun] no infra task", "{'error:HTTPError5xx': 1}"], 1),
    ("5: HTTP 400 is an unlisted type", m_err("C2-sel-0002", "http4"), {}, ["UNRULED type 'error:HTTPError400': 1 task(s)"], 1),
    ("5: self-check exception after a draft (script_repair.py in the task's dir) is listed infra", m_err("C2-sel-0002", "oserr", extra_files=("script_repair.py",)), {},
     [S + "[hard76/rerun] no infra task", "{'self-check step exception after a >=100-frame draft': 1}"], 1),
    ("5: E109B_RULED value not method/infra", None, dict(ruled="error:KeyError=maybe"), [S + "[rulings] E109B_RULED parses", "error:KeyError=maybe"], 1),
    ("5: a listed infra type cannot be ruled method", None, dict(ruled=RL + ",error:URLError=method"), [S + "[rulings] no ruling on a type spec 3 already lists", "error:URLError"], 1),
    ("5: a listed method type cannot be ruled infra", None, dict(ruled=RL + ",JSON re-ask exhausted=infra"), [S + "[rulings] no ruling on a type spec 3 already lists", "JSON re-ask exhausted"], 1),
    ("5: duplicate ruling key", None, dict(ruled=RL + ",error:KeyError=infra"), [S + "[rulings] no key ruled twice", "error:KeyError"], 1),
    ("3: JSONDecodeError with plan.json in its own dir is not 'JSON re-ask exhausted'", m_err("P3-test3-0001", "json", extra_files=("plan.json",)), {},
     ["UNRULED type 'JSONDecodeError:after_plan': 1 task(s)"], 1),
    ("3: JSONDecodeError with a re-ask count short of 2 is held", m_err("P3-test3-0001", "json", fields={"stage": "A_plan", "reasks": 1}), {},
     ["UNRULED type 'JSONDecodeError:stage=A_plan,reasks=1': 1 task(s)"], 1),
    ("3: timeout naming script.py with no script.py in its own dir is held", m_err("P4-test3-0001", "tout", drop_files=("script.py",)), {},
     ["UNRULED type 'TimeoutExpired:no_script.py_in_dir': 1 task(s)"], 1),
    ("3: timeout on script_repair.py (self-check rerun) is held", m_err("P4-test3-0001", "tout_rep"), {}, ["UNRULED type 'TimeoutExpired:D_rerun': 1 task(s)"], 1),
    ("3: no draft but fewer than 9 runs is not the repair cap", m_cap_8, {}, ["UNRULED type 'timing:no_draft_and_not_9_runs': 1 task(s)"], 1),
    ("3: nine runs but >= 100 frames left and no clip is not the repair cap", m_cap_100, {}, ["UNRULED type 'no_clip_with_100plus_frames:draft_frames<100': 1 task(s)"], 1),
    ("3: clip from a 9th run with rc!=0 and >= 100 frames is held", m_clipx, {}, ["UNRULED type 'clip_after_rc_nonzero_9th_run': 1 task(s)"], 1),
    ("3: the same clip ruled infra cannot stand as a final row", m_clipx, dict(ruled=RL + ",clip_after_rc_nonzero_9th_run=infra"),
     [S + "[unseen300/rerun] no infra task", "{'clip_after_rc_nonzero_9th_run': 1}"], 1),
    ("1: generator call without a clip is held", lambda r: w(f"{r}/rerun/run/P3-test-0001/video.mp4", text="synthetic\n"), {},
     ["UNRULED type 'no_clip_after_gen_call:draft_frames<100': 1 task(s)"], 1),
    ("1: ...and ruled method it breaks calls == clips", lambda r: w(f"{r}/rerun/run/P3-test-0001/video.mp4", text="synthetic\n"),
     dict(ruled=RL + ",no_clip_after_gen_call:draft_frames<100=method"), [S + "[subset100/rerun] calls invariant", ": 1 task(s)"], 1),
    ("1: void list not given", None, dict(drop=("E109B_VOID",)), [S + "[void] E109B_VOID given and present"], 1),
    ("1: void row names a task outside the 52", m_void(lambda rr: rr + [dict(rr[0], task="P1-test3-0099")]), {}, [S + "[void] no void row names a task outside the 52", "P1-test3-0099"], 1),
    ("1: task with more than 3 attempts in all", m_void(lambda rr: rr + [dict(rr[1], attempt=3)]), {}, [S + "[void] no task has more than 3 attempts in all", "P2-test3-0001"], 1),
    ("1: void row missing a field", m_void(lambda rr: [{k: v for k, v in rr[0].items() if k != "log"}] + rr[1:]), {}, [S + "[void] every void row has task, split, attempt, class, gen_calls, log", "1 row(s)"], 1),
    ("1: void attempts with a gap", m_void(lambda rr: [rr[0], rr[1], dict(rr[2], attempt=3)]), {}, [S + "[void] each task's voided attempts are numbered 1..k"], 1),
    ("1: void row split differs from the task list", m_void(lambda rr: [dict(rr[0], split="unseen300")] + rr[1:]), {}, [S + "[void] each void row's split is its task's split"], 1),
    ("1: a method failure in the void list", m_void(lambda rr: [dict(rr[0], **{"class": "JSON re-ask exhausted"})] + rr[1:]), {}, [S + "[void] void class is one of"], 1),
    ("2: void class outside the token list (e.g. 'clip')", m_void(lambda rr: [dict(rr[0], **{"class": "clip"})] + rr[1:]), {}, [S + "[void] void class is one of", "C2-sel-0001"], 1),
    ("2: void log null", m_void(lambda rr: [dict(rr[0], log=None)] + rr[1:]), {}, [S + "[void] void log is a non-empty string naming an existing file", "C2-sel-0001"], 1),
    ("2: void log names no existing file", m_void(lambda rr: [dict(rr[0], log="logs/none.log")] + rr[1:]), {}, [S + "[void] void log is a non-empty string naming an existing file"], 1),
    ("1: JSONDecodeError without proof of three failed replies is held", m_err("P3-test3-0001", "json"), {}, ["UNRULED type 'json_error_unproven': 1 task(s)"], 1),
    ("1: saved replies that are not three failures are held", m_err("P3-test3-0001", "json", fields={"replies": ["not json", "still not"]}), {},
     ["UNRULED type 'json_error_replies_not_three_failures': 1 task(s)"], 1),
    ("1: saved replies of which one parses are held", m_err("P3-test3-0001", "json", fields={"replies": ["not json", '{"objects": []}', "still not"]}), {},
     ["UNRULED type 'json_error_replies_not_three_failures': 1 task(s)"], 1),
    ("1: task ruling on a task of a listed class", None, dict(ruled=RL + ",task:P4-test3-0001=method"), [S + "[unseen300/rerun] task rulings name held tasks only", "1 ruling(s)"], 1),
    ("1: task covered by a task ruling and a type ruling", None, dict(ruled=RL + ",task:C2-sel-0002=method"), [S + "[hard76/rerun] no task covered by both a task ruling and a type ruling"], 1),
    ("1: task ruling for a task outside the 52", None, dict(ruled=RL + ",task:P1-test3-0099=method"), [S + "[rulings] E109B_RULED parses", "task:P1-test3-0099=method"], 1),
    ("1: duplicate task ruling key", m_err("P3-test3-0001", "json"), dict(ruled=RL + ",task:P3-test3-0001=method,task:P3-test3-0001=infra"), [S + "[rulings] no key ruled twice", "task:P3-test3-0001"], 1),
    ("4: an Ours source changed (sha256 pin)", lambda r: open(f"{r}/PV/exp/results/EXP-061/readout_20261104/scores/c2sel-restricted.jsonl", "a").write("\n"), {},
     [S + "[pins] sha256 of ours_hard_c2"], 1),
    ("4: an old-row source changed (sha256 pin)", lambda r: open(f"{r}/CK/EXP-078/v1score/per_task_v1b.jsonl", "a").write("\n"), {}, [S + "[pins] sha256 of v1b"], 1),
    ("3: a crash after rerun outcomes began to be evaluated keeps the locks", lambda r: os.remove(f"{r}/PV/data/physspec/v1/hidden/test3/P1-test3-0001.json"), {},
     [S + "[unseen300/rerun] loads without error (FileNotFoundError)", "lock files kept", "docs/DECISIONS.md"], 1, True),
    ("5 (Ours): Hard Ours not pinned to the bf16 set", lambda r: edit_json(f"{r}/PV/readouts/readouts/tab4_delta/tab4_delta.json", lambda o: o["rec"]["hard"].__setitem__("paired_mean_unrounded", 31.58)), {},
     [S + "[ours/hard76] Hard Ours is the bf16 R9 set"], 1),
    # one named cell changed at a time: the stop must name that column's split (four of the five columns print 50.0, so only this tells them apart)
    ("5 (Ours): Table 4 Unseen cell differs from the per-task Ours rate", lambda r: tab4_write(r, cells={"Unseen": "51.0"}), {},
     [S + "[ours/unseen300] Ours pass recomputed over the 300 = 50.0, Table 4 cell 51.0", "ok   [ours/hard76] Ours pass recomputed", "ok   [ours/subset100] Ours Pass recomputed", "ok   [ours/subset100] Ours Indep. recomputed"], 1),
    ("5 (Ours): Table 4 Hard cell differs", lambda r: tab4_write(r, cells={"Hard": "51.0"}), {},
     [S + "[ours/hard76] Ours pass recomputed over the 76 = 50.0, Table 4 cell 51.0", "ok   [ours/unseen300] Ours pass recomputed", "ok   [ours/subset100] Ours Pass recomputed", "ok   [ours/subset100] Ours Indep. recomputed"], 1),
    ("5 (Ours): Table 4 Pass cell differs", lambda r: tab4_write(r, cells={"Pass": "51.0"}), {},
     [S + "[ours/subset100] Ours Pass recomputed over the 100 = 50.0, Table 4 cell 51.0", "ok   [ours/subset100] Ours Indep. recomputed", "ok   [ours/unseen300] Ours pass recomputed", "ok   [ours/hard76] Ours pass recomputed"], 1),
    ("5 (Ours): Table 4 Indep. cell differs", lambda r: tab4_write(r, cells={"Indep.": "51.0"}), {},
     [S + "[ours/subset100] Ours Indep. recomputed over the 80 = 50.0, Table 4 cell 51.0", "ok   [ours/subset100] Ours Pass recomputed", "ok   [ours/unseen300] Ours pass recomputed", "ok   [ours/hard76] Ours pass recomputed"], 1),
    ("5 (Ours): Table 4 body still in the old column order under the D-661 header (cells would be read under the wrong names)", lambda r: tab4_write(r, order=TAB4_OLD_ORDER), {},
     [S + "[ours/hard76] Ours pass recomputed over the 76 = 50.0, Table 4 cell 54.0"], 1),
    ("5 (Ours): Table 4 row missing", lambda r: open(f"{r}/PV/paper/tables/gen/main_compact.tex", "w").write("% empty\n"), {}, [S + "[ours/subset100] Table 4 source has exactly one", ": 0 such rows"], 1),
    ("5 (Ours): Table 4 row one cell short", lambda r: tab4_write(r, drop="Hard"), {}, [S + "[ours/subset100] Table 4 source has exactly one", ": 8 cells in the row, 9 in the header"], 1),
    ("5 (Ours): Table 4 header lacks a column", lambda r: hdr_write(r, tuple(n for n in TAB4_ORDER if n != "Hard")), {},
     [S + "[ours/subset100] Table 4 source has exactly one", ": no single header row naming the seven columns"], 1),
    ("5 (Ours): Table 4 header names a column twice", lambda r: hdr_write(r, tuple("Pass" if n == "Hard" else n for n in TAB4_ORDER)), {},
     [S + "[ours/subset100] Table 4 source has exactly one", ": no single header row naming the seven columns"], 1),
    ("5 (Ours): Table 4 header file missing", lambda r: os.remove(f"{r}/PV/paper/tables/main_results.tex"), {}, [S + "[tab4] loads without error (FileNotFoundError)"], 1),
    ("4 (guard): duplicate split name", None, dict(extra={"E109B_SPLITS": "hard76,hard76"}), ["STOPPED: E109B_SPLITS must name each"], 1),
    ("4 (guard): lock file of another read", lambda r: w(f"{r}/out/read109b_hard76.lock", text="pid 1\n"), {}, ["refusing:", "read109b_hard76.lock"], 2),
    ("extra: per-task says clip but timing.json has no drafted run", m_clip_no_draft, {}, [S + "[unseen300/rerun] per-task delivered agrees with the run dir"], 1),
    ("extra: per-task status disagrees with the score rows (real read)", lambda r: edit_rows(f"{r}/rerun/pt_unseen300.jsonl", lambda rr: [dict(x, m014_status="pass") if x["task"] == "P2-test3-0001" else x for x in rr]), {},
     [S + "[unseen300/rerun] per-task statuses reconcile with a recomputation from the score rows (as readvc.py l.205-206) : 1 task(s)", "lock files kept", "docs/DECISIONS.md"], 1, True),
    ("extra: per-task fail reason disagrees with the run dir", lambda r: edit_rows(f"{r}/rerun/pt_subset100.jsonl", lambda rr: [dict(x, v1_fail_reason="no output") if x["task"] == "P3-test-0001" else x for x in rr]), {},
     [S + "[subset100/rerun] per-task v1_fail_reason agrees with the run dir"], 1),
    ("extra: per-task table lacks a column", lambda r: edit_rows(f"{r}/rerun/pt_hard76.jsonl", lambda rr: [{k: v for k, v in x.items() if k != "v1_fail_reason"} for x in rr]), {},
     [S + "[hard76/rerun] per-task table has the columns the old readers consumed", "v1_fail_reason"], 1),
    ("extra: stray task dir in the shared run dir", lambda r: w(f"{r}/rerun/run/P1-test3-0099/timing.json", timing("P1-test3-0099", 1, True)), {},
     [S + "[subset100/rerun] run dir holds no task dir outside the 52", "P1-test3-0099"], 1),
    ("extra: rerun inputs not given", None, dict(drop=("E109B_RUN_HARD76",)), [S + "[hard76/rerun] rerun inputs given and present"], 1),
    ("extra: task list changed (sha)", lambda r: open(f"{r}/PV/exp/queue/EXP-109b_tasks.txt", "a").write("# edited\n"), {}, [S + "[list] task list sha256[:16] is the frozen"], 1),
    ("extra: readvc.json saved row does not reproduce (real read)", lambda r: edit_json(f"{r}/PV/readouts/readouts/e109/readvc.json", lambda o: o["unseen300"].__setitem__("pass_n", o["unseen300"]["pass_n"] + 1)) or repin(r), {},
     [S + "[unseen300/old] readvc.json's saved row reproduces"], 1),
    ("extra: read078_v1_out.txt MAIN line does not reproduce (real read)", lambda r: open(f"{r}/PV/readouts/readouts/e078/read078_v1_out.txt", "w").write(
        "MAIN v1b, no draft = fail: m0.1.4 n=100 Recon 1.0 V1 2.0 diff 3.0 [4.0, 5.0] | m-ind n=80 Recon 1.0 V1 2.0 diff 3.0 [4.0, 5.0] | line MET\n") and repin(r), {},
     [S + "[subset100/old] copied row()/boot() reproduce read078_v1_out.txt's MAIN line"], 1),
]

# hand-checkable expected numbers of the clean fixture (variant A); see old100/oldvc/RERUN above. Ours = 50.0 everywhere.
EXPECT = {
    "subset100": dict(  # 10 old passes (P4-test-0001..0010) + P1-test-0001 rerun pass; Indep. 8 + 1 over 80; Unmeas. 20 C3 + 3 no-clip -> 20 + P2 unmeas + P3 cap
        merged=dict(pass_n=11, pass_rate=11.0, indep_pass_n=9, indep_rate=11.25, unmeas_n=22, unmeas=22.0, calls_mean=0.99, ours_m014_rate=50.0, ours_mind_rate=50.0),
        old=dict(pass_n=10, pass_rate=10.0, indep_pass_n=8, indep_rate=10.0, unmeas_n=23, unmeas=23.0, calls_mean=0.97),
        diff={"merged": {"diff_m014": 39.0, "diff_mind": 38.75}, "old": {"diff_m014": 40.0, "diff_mind": 40.0}},
        rounds={"0": 1, "1": 1, "no draft after 9 runs": 1},
        llm={"P1-test-0001": 4, "P2-test-0001": 5, "P3-test-0001": 11},
        llm_dist=dict(n=3, median=5.0, q1=4.5, q3=8.0, max=11.0, total=20.0), wall_dist=dict(n=3, median=120.0, q1=115.0, q3=155.0, max=190.0, total=420.0),
        gen=dict(counted=2, voided=0, total=2, voided_attempts=0),
        noclip={"repair cap reached (9 runs, under 100 frames)": 1}),
    "unseen300": dict(  # 30 old passes + P1-test3-0001; Unmeas. 50 C3 + 4 no-clip -> 50 + 2 errors; Calls 296 -> 298 clips; Ours 150 / 300
        merged=dict(pass_n=31, rate=100 * 31 / 300, unmeas_n=52, unmeas=100 * 52 / 300, calls_mean=298 / 300, ours_rate=50.0),
        old=dict(pass_n=30, rate=10.0, unmeas_n=54, unmeas=18.0, calls_mean=296 / 300, ours_rate=50.0),
        diff={"merged": {"diff_m014": 100 * (150 - 31) / 300}, "old": {"diff_m014": 40.0}},
        rounds={"2": 1, "0": 1, "no timing.json: JSON re-ask exhausted": 1, "no timing.json: script run over 3600 s": 1},
        llm={"P1-test3-0001": 6, "P2-test3-0001": 4, "P3-test3-0001": None},
        llm_dist=dict(n=2, median=5.0, q1=4.5, q3=5.5, max=6.0, total=10.0), wall_dist=dict(n=2, median=120.0, q1=115.0, q3=125.0, max=130.0, total=240.0),
        gen=dict(counted=2, voided=2, total=4, voided_attempts=2),
        noclip={"JSON re-ask exhausted": 1, "script run over 3600 s": 1}),
    "hard76": dict(  # 5 old passes, rerun adds none; Unmeas. 10 + 2 no-clip -> 10 + 1 (KeyError ruled method); Calls 74 -> 75; Ours 38 / 76
        merged=dict(pass_n=5, rate=100 * 5 / 76, unmeas_n=11, unmeas=100 * 11 / 76, calls_mean=75 / 76, ours_rate=50.0),
        old=dict(pass_n=5, rate=100 * 5 / 76, unmeas_n=12, unmeas=100 * 12 / 76, calls_mean=74 / 76, ours_rate=50.0),
        diff={"merged": {"diff_m014": 100 * 33 / 76}, "old": {"diff_m014": 100 * 33 / 76}},
        rounds={"3": 1, "no timing.json: error:KeyError": 1},
        llm={"C2-sel-0001": 7, "C2-sel-0002": None},
        llm_dist=dict(n=1, median=7.0, q1=7.0, q3=7.0, max=7.0, total=7.0), wall_dist=dict(n=1, median=140.0, q1=140.0, q3=140.0, max=140.0, total=140.0),
        gen=dict(counted=1, voided=0, total=1, voided_attempts=1),
        noclip={"error:KeyError": 1}),
}


def merged_status_A():
    m_old, i_old = old100("A")
    up = {"P1-test-0001": "pass", "P2-test-0001": "unmeasurable", "P3-test-0001": "draft_fail:draft_frames<100"}
    st = oldvc("A")
    st.update({"P1-test3-0001": "pass", "P2-test3-0001": "gate_fail", "P3-test3-0001": "draft_fail:no output", "P4-test3-0001": "draft_fail:no output",
               "C2-sel-0001": "measure_fail", "C2-sel-0002": "draft_fail:no output"})
    return (m_old, i_old), (dict(m_old, **up), dict(i_old, **up)), oldvc("A"), st


def check_clean_numbers(root):
    bad = []
    J = {s: json.load(open(f"{root}/out/read109b_{s}.json")) for s in SPL}
    for s in SPL:
        e, j = EXPECT[s], J[s]
        if not j.get("synthetic"):
            bad.append(f"{s}: output not flagged synthetic")
        for tag in ("merged", "old"):
            for k, v in e[tag].items():
                if not close(float(j[tag][k]), float(v)):
                    bad.append(f"{s} {tag}.{k} = {j[tag][k]} != {v}")
            for k, v in e["diff"][tag].items():
                if not close(j[tag][k]["mean"], v):
                    bad.append(f"{s} {tag}.{k}.mean = {j[tag][k]['mean']} != {v}")
        rr = j["rerun"]
        for key, want in (("repair_rounds_to_draft", e["rounds"]), ("no_clip_by_reason", e["noclip"])):
            if rr[key] != want:
                bad.append(f"{s} {key} {rr[key]}")
        for key, want in (("llm_calls", e["llm_dist"]), ("wall_s", e["wall_dist"])):
            if any(not close(rr[key][k], v) for k, v in want.items()):
                bad.append(f"{s} {key} {rr[key]}")
        if any(rr["generator_calls"][k] != v for k, v in e["gen"].items()):
            bad.append(f"{s} generator_calls {rr['generator_calls']}")
        for t, n in e["llm"].items():
            if rr["per_task"][t]["llm_calls"] != n:
                bad.append(f"{s} {t} llm_calls {rr['per_task'][t]['llm_calls']} != {n}")
    # every paired difference and interval against an independent bootstrap on the hand-built arrays
    (m_old, i_old), (m_new, i_new), st_old, st_new = merged_status_A()
    T = sorted(T100); SE = [t for t in T if not t.startswith("C3")]
    rec = np.array([k < 50 for k in range(100)], float); ind = np.array([k < 40 for k in range(80)], float)
    refs = {("subset100", "merged", "diff_m014"): boot_ref(rec - np.array([m_new[t] == "pass" for t in T], float)),
            ("subset100", "merged", "diff_mind"): boot_ref(ind - np.array([i_new[t] == "pass" for t in SE], float)),
            ("subset100", "old", "diff_m014"): boot_ref(rec - np.array([m_old[t] == "pass" for t in T], float)),
            ("subset100", "old", "diff_mind"): boot_ref(ind - np.array([i_old[t] == "pass" for t in SE], float))}
    for s, L, n_ours in (("unseen300", sorted(T300), 150), ("hard76", sorted(T76), 38)):
        ours = np.array([k < n_ours for k in range(len(L))], float)
        refs[(s, "merged", "diff_m014")] = boot_ref(ours - np.array([st_new[t] == "pass" for t in L], float))
        refs[(s, "old", "diff_m014")] = boot_ref(ours - np.array([st_old[t] == "pass" for t in L], float))
        ref = boot_ref([st_new[t] == "pass" for t in L])
        if not (close(J[s]["merged"]["lo"], ref[1]) and close(J[s]["merged"]["hi"], ref[2])):
            bad.append(f"{s} merged pass interval vs {ref}")
    for (s, tag, k), ref in refs.items():
        d = J[s][tag][k]
        if not (close(d["mean"], ref[0]) and close(d["lo"], ref[1]) and close(d["hi"], ref[2]) and d["includes_0"] == (ref[1] <= 0 <= ref[2])):
            bad.append(f"{s} {tag}.{k} {d} vs ref {ref}")
    if J["unseen300"]["rerun"]["per_task"]["P1-test3-0001"]["stale_error_json"] is not True:
        bad.append("stale error.json next to timing.json not seen")
    return bad


def main():
    keep = "--keep" in sys.argv
    base = tempfile.mkdtemp(prefix="E109B_SYNTHETIC_")
    print(f"SYNTHETIC fixtures under {base}\n")
    fresh = lambda name, variant="A": build(f"{base}/{name}", variant)
    try:
        # A  clean merge (real mode on the synthetic root)
        root = fresh("clean")
        rc, out = run(root)
        print("---- clean real read on the SYNTHETIC fixture (reader output, from the first result block) ----")
        print(out[out.find("\n== subset100:"):].rstrip() if "\n== subset100:" in out else out.rstrip())
        print("---- end of reader output ----\n")
        record("A: clean real read exits 0 and writes the three json (and keeps the three lock files)", rc == 0 and jsons(root) == [f"read109b_{s}.json" for s in sorted(SPL)]
               and all(os.path.exists(f"{root}/out/read109b_{s}.lock") for s in SPL), f"rc={rc} {jsons(root)}")
        bad = check_clean_numbers(root) if rc == 0 else ["no output"]
        record("A: merged / old numbers, Ours paired differences on all three splits, intervals, repair rounds, LLM-call / wall-clock distributions, generator calls with voided attempts", not bad, "; ".join(bad[:6]))
        record("A: leak detector flags the real read's output (positive control)", bool(leaks(out)), "")
        rx = fresh("clipx_method")
        m_clipx(rx)
        rcx, _ = run(rx, ruled=DEFAULT_RULED + ",clip_after_rc_nonzero_9th_run=method")
        jx = json.load(open(f"{rx}/out/read109b_unseen300.json")) if rcx == 0 else {}
        okx = rcx == 0 and all(close(float(jx["merged"][k]), float(v)) for k, v in EXPECT["unseen300"]["merged"].items()) and \
            jx["rerun"]["repair_rounds_to_draft"].get("8, last run rc!=0") == 1 and jx["rerun"]["per_task"]["P2-test3-0001"]["status"] == "gate_fail"
        record("A: rc!=0 9th-run clip ruled method keeps its clip and rows (numbers as clean, repair round '8, last run rc!=0')", okx, f"rc={rcx}")
        record("A: a JSONDecodeError with stage A_plan and 2 re-asks recorded is 'JSON re-ask exhausted' (clean fixture)", "'JSON re-ask exhausted': 1" in out, "")
        rj = fresh("json_replies_3")
        m_err("P3-test3-0001", "json", fields={"replies": ["not json", "```json\n{bad\n```", "still not"]})(rj)
        rcj, outj = run(rj, dry=True)
        record("A: three saved planner replies that json_of() cannot parse also prove 'JSON re-ask exhausted'", rcj == 0 and "'JSON re-ask exhausted': 1" in outj, f"rc={rcj}")
        rt = fresh("task_ruling")
        m_err("P3-test3-0001", "json")(rt)
        rct, outt = run(rt, dry=True, ruled=DEFAULT_RULED + ",task:P3-test3-0001=method")
        record("A: a per-task ruling clears a held task ('json_error_unproven' ruled method for that task)", rct == 0 and "'json_error_unproven': 1" in outt, f"rc={rct}")
        rg = fresh("gen_rounds")
        w(f"{rg}/rerun/run/manifest_round0.json", [{"case_id": t} for t in ("P1-test-0001", "P2-test-0001", "P1-test3-0001", "P2-test3-0001", "C2-sel-0001")])
        w(f"{rg}/rerun/run/manifest_round1.json", [{"case_id": "P1-test-0001"}])
        rcg, _ = run(rg)
        G = {s: json.load(open(f"{rg}/out/read109b_{s}.json"))["rerun"]["generation_rounds"] for s in SPL} if rcg == 0 else {}
        record("A: generation rounds behind the clips are read from the run dir's manifests (subset: 1 task with 2 rounds, 3 rounds in all)",
               rcg == 0 and (G["subset100"]["tasks_more_than_one_round"], G["subset100"]["rounds_total"], G["unseen300"]["rounds_total"], G["hard76"]["rounds_total"]) == (1, 3, 2, 1), f"rc={rcg} {G}")
        J0 = json.load(open(f"{root}/out/read109b_subset100.json"))["rerun"]["generation_rounds"] if rc == 0 else {}
        record("A: without manifests the output says generation rounds cannot be told", "cannot be told" in J0.get("note", ""), str(J0))
        LK = json.load(open(f"{root}/out/read109b_subset100.lock")) if rc == 0 else {}
        ptp = f"{root}/rerun/pt_subset100.jsonl"
        record("A: the lock records the sha16 of the rerun inputs (per-task table, score files, void list, the tasks' run files)",
               LK.get("input_sha16", {}).get(ptp) == hashlib.sha256(open(ptp, "rb").read()).hexdigest()[:16] and f"{root}/rerun/void.jsonl" in LK["input_sha16"]
               and f"{root}/rerun/run/P1-test-0001/timing.json" in LK["input_sha16"], "")
        # D  single-read guard
        mt = {f: os.path.getmtime(f"{root}/out/{f}") for f in jsons(root)}
        rc2, out2 = run(root)
        record("D: second real read refuses (exit 2) and leaves the json untouched", rc2 == 2 and "refusing" in out2 and mt == {f: os.path.getmtime(f"{root}/out/{f}") for f in jsons(root)}, f"rc={rc2}")
        rc3, out3 = run(root, extra={"E109B_SPLITS": "hard76"})
        record("D: refusal also holds for a single split already read", rc3 == 2 and "read109b_hard76.json" in out3, f"rc={rc3}")
        r1 = fresh("one_split")
        rc4, out4 = run(r1, extra={"E109B_SPLITS": "hard76"})
        record("D: E109B_SPLITS=hard76 reads and writes only hard76", rc4 == 0 and jsons(r1) == ["read109b_hard76.json"] and "== subset100" not in out4, f"rc={rc4} {jsons(r1)}")
        rcc = fresh("concurrent")
        ps = [subprocess.Popen([sys.executable, "-I", READER], env=env_for(rcc, extra={"E109B_SPLITS": "hard76"}), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for _ in range(2)]
        codes = sorted(p.wait(timeout=900) for p in ps)
        record("D: two concurrent real reads of one split: exactly one reads, the other refuses", codes == [0, 2] and jsons(rcc) == ["read109b_hard76.json"], f"codes={codes}")
        rcp = fresh("copy_path")
        cp = f"{base}/elsewhere/read109b.py"
        os.makedirs(os.path.dirname(cp)); shutil.copy(READER, cp)
        rc5, out5 = run(rcp, reader=cp)
        record("D: a copy outside the canonical path refuses a real read (exit 2) before reading", rc5 == 2 and "refusing: a real read runs only from" in out5 and "[list]" not in out5 and not jsons(rcp), f"rc={rc5}")
        spec = importlib.util.spec_from_file_location("read109b_under_test", READER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.__file__ = cp
        g_out = mod.reader_committed()[0]
        mod.__file__ = f"{PV_REAL}/readouts/readouts/e078/read078_v1.py"  # a tracked, unmodified file (positive control)
        g_in = mod.reader_committed()
        mod.__file__ = READER
        record("D: reader_committed() is False for a file git does not track, True (with a commit hash) for a tracked clean one", g_out is False and g_in[0] is True and len(g_in[1]) == 40, f"{g_out} {g_in}")
        if not mod.reader_committed()[0]:  # while uncommitted: the real reader must stop at the git gate before opening any input
            before = sorted(os.listdir(HERE))
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp"), "LANG": "C.UTF-8", "E109B_SPLITS": "hard76",
                   "E109B_PT_HARD76": f"{base}/never_opened.jsonl", "E109B_VOID": f"{base}/never_opened_void.jsonl"}
            p = subprocess.run([sys.executable, "-I", READER], env=env, capture_output=True, text=True, timeout=300)
            o6 = p.stdout + p.stderr
            record("D: real read of the uncommitted reader stops at the git gate (exit 1) before the task list, rulings or any rerun input",
                   p.returncode == 1 and "git: tracked, committed, unmodified: False" in o6 and "[list]" not in o6 and "[rulings]" not in o6 and sorted(os.listdir(HERE)) == before, f"rc={p.returncode}")
        else:
            record("D: git gate (skipped: read109b.py is committed now; reader_committed() is tested above)", True)
        p1 = mod.paired(np.array([1.0] * 3 + [0.0] * 97)); p2 = mod.paired(np.array([-1.0] * 3 + [0.0] * 97)); p3 = mod.paired(np.array([1.0] * 10 + [0.0] * 90))
        record("D: interval endpoint exactly 0 counts as including 0 (lo == 0, hi == 0); a positive interval excludes 0",
               p1["lo"] == 0.0 and p1["includes_0"] and p2["hi"] == 0.0 and p2["includes_0"] and p3["lo"] > 0 and not p3["includes_0"], f"{p1} {p2} {p3}")
        # Table 4 cells are located by column name (D-661 reordered the columns): seven distinct cells under three column orders
        src_keep, ud = dict(mod.SRC), f"{base}/tab4_unit"
        os.makedirs(ud)
        vals = {"Verified": "11.1", "Indep.": "22.2", "Hard": "33.3", "Unseen": "44.4", "Pass": "55.5", "Unmeas.": "6.6", "Calls": "7.77"}
        want = {"verified": "11.1", "indep": "22.2", "hard": "33.3", "unseen": "44.4", "pass": "55.5", "unmeas": "6.6", "calls": "7.77"}
        mod.SRC["tab4"], mod.SRC["tab4_hdr"] = f"{ud}/b.tex", f"{ud}/h.tex"
        got = []
        for order in (TAB4_ORDER, TAB4_OLD_ORDER, ("Pass", "Calls", "Unseen", "Verified", "Unmeas.", "Hard", "Indep.")):
            w(f"{ud}/h.tex", text=tab4_hdr(order)); w(f"{ud}/b.tex", text=ours_row(order=order, cells=vals) + "\n")
            got.append((mod.tab4_header() == [n.lower().rstrip(".") for n in order], mod.tab4_ours_row() == want))
        w(f"{ud}/h.tex", text=tab4_hdr() + tab4_hdr())
        two = mod.tab4_ours_row()
        w(f"{ud}/h.tex", text=tab4_hdr().replace("& Method &", "& Methods &"))
        none = mod.tab4_ours_row()
        mod.SRC.clear(); mod.SRC.update(src_keep)
        record("D: Table 4 cells are read by column name: seven distinct cells map to their names under three column orders; two header rows or none are refused",
               got == [(True, True)] * 3 and isinstance(two, str) and isinstance(none, str), f"{got} {two!r} {none!r}")
        rro = fresh("tab4_reordered")
        hdr_write(rro, TAB4_OLD_ORDER); tab4_write(rro, order=TAB4_OLD_ORDER)
        rcro, outro = run(rro, dry=True)
        record("D: header and body reordered together (the order before D-661) read as the clean fixture (dry, exit 0, four Ours cells ok)",
               rcro == 0 and all(x in outro for x in ("ok   [ours/unseen300] Ours pass recomputed over the 300 = 50.0, Table 4 cell 50.0", "ok   [ours/hard76] Ours pass recomputed over the 76 = 50.0, Table 4 cell 50.0",
                                                      "ok   [ours/subset100] Ours Pass recomputed over the 100 = 50.0, Table 4 cell 50.0", "ok   [ours/subset100] Ours Indep. recomputed over the 80 = 50.0, Table 4 cell 50.0")), f"rc={rcro}")
        # D-656 addendum 22: the ruled class infra_no_bpy is accepted like the listed ones (dry, exit 0)
        rnb = fresh("void_infra_no_bpy")
        m_void(lambda rr: rr[:2] + [dict(rr[2], **{"class": "infra_no_bpy"})])(rnb)
        rcnb, outnb = run(rnb, dry=True)
        record("D: void class infra_no_bpy (D-656 addendum 22) is accepted (dry, exit 0, void class check ok)",
               rcnb == 0 and "ok   [void] void class is one of" in outnb and "infra_no_bpy" in outnb, f"rc={rcnb}")
        # D-656 addendum 23: operator_stop rows are listed but do not count toward the 3-attempt cap; a third capped void still stops
        ros = fresh("void_operator_stop")
        m_void(lambda rr: rr + [dict(rr[2], attempt=3, **{"class": "operator_stop"})])(ros)  # P2-test3-0001: gen_oom, taskset_fatal, operator_stop + counted = 4
        rcos, outos = run(ros, dry=True)
        rcap = fresh("void_cap_still_bites")
        m_void(lambda rr: rr + [dict(rr[2], attempt=3, **{"class": "node_lost"}), dict(rr[2], attempt=4, **{"class": "operator_stop"})])(rcap)
        rccap, outcap = run(rcap, dry=True)
        record("D: an operator_stop void is accepted and not counted toward the cap (4 attempts with one operator_stop: exit 0); three capped voids still stop",
               rcos == 0 and "ok   [void] no task has more than 3 attempts" in outos and rccap == 1 and "STOP [void] no task has more than 3 attempts" in outcap and "P2-test3-0001" in outcap,
               f"rc={rcos},{rccap}")
        # C  dry mode
        ra, rb = fresh("dry_A", "A"), fresh("dry_B", "B")
        rca, oa = run(ra, dry=True)
        rcb, ob = run(rb, dry=True)
        record("C: dry run exits 0, writes nothing, creates no lock", rca == 0 and not os.listdir(f"{ra}/out") and rcb == 0 and not os.listdir(f"{rb}/out"), f"rc={rca},{rcb}")
        record("C: dry output has no VideoCoCo pass count, rate, Unmeas., Calls or difference", not leaks(oa) and not leaks(ob), f"{leaks(oa)} {leaks(ob)}")
        record("C: dry output is byte-identical for two fixtures that differ only in outcomes", oa.replace(ra, "<ROOT>") == ob.replace(rb, "<ROOT>"), "outputs differ")
        record("C: dry output names no listed task (counts only)", not any(t in oa for t in ALL_LISTED), [t for t in ALL_LISTED if t in oa])
        rs = fresh("dry_stop")
        os.remove(f"{rs}/rerun/run/P3-test3-0001/error.json")
        rcs, os_ = run(rs, dry=True)
        record("C: a dry run with a stop exits 1, with counts and no outcome", rcs == 1 and "STOP [unseen300/rerun] every listed task has a terminal state" in os_ and not leaks(os_) and "P3-test3-0001" not in os_, f"rc={rcs}")
        rm_ = fresh("dry_no_eval")
        edit_rows(f"{rm_}/rerun/pt_unseen300.jsonl", lambda rr: [dict(x, m014_status="pass") if x["task"] == "P2-test3-0001" else x for x in rr])
        edit_json(f"{rm_}/PV/readouts/readouts/e109/readvc.json", lambda o: o["unseen300"].__setitem__("pass_n", o["unseen300"]["pass_n"] + 1))
        repin(rm_)  # the pins are not what this case tests
        rcm, om = run(rm_, dry=True)
        record("C: dry mode evaluates no pass / fail (a status mismatch and a non-reproducing old row both pass dry; the real read stops on them)", rcm == 0 and "statuses reconcile" not in om and "saved row reproduces" not in om and "MAIN line" not in om, f"rc={rcm}")
        rsec = fresh("dry_secret")
        m_secret(rsec)
        rcq, oq = run(rsec, dry=True)
        record("C: an exception is reported by type only, never with row content", rcq == 1 and "loads without error (JSONDecodeError)" in oq and "SECRET" not in oq, f"rc={rcq}")
        # B  stop cases
        for k, case in enumerate(STOP_CASES):
            (name, mut, kw, subs, want_rc), kept = case[:5], (case[5] if len(case) > 5 else False)
            r = fresh(f"stop{k:02d}")
            if mut:
                mut(r)
            rc, out = run(r, **kw)
            locks = [f for f in os.listdir(f"{r}/out") if f.endswith(".lock")]
            lock_ok = len(locks) == 3 if kept else not [f for f in locks if not (want_rc == 2 and f == "read109b_hard76.lock")]
            ok = rc == want_rc and all(x in out for x in subs) and not jsons(r) and (want_rc == 2 or "STOPPED" in out) and lock_ok
            record("B " + name, ok, f"rc={rc}; tail: {out.strip().splitlines()[-3:] if out.strip() else ''}")
    finally:
        if not keep:
            shutil.rmtree(base, ignore_errors=True)
    n_ok = sum(ok for _, ok, _ in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} passed" + ("" if keep else f"; fixtures removed ({base})"))
    sys.exit(0 if n_ok == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
