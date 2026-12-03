#!/usr/bin/env python3
"""research 2026-11-10: EXP-108g (NEWTON public loop on Unseen 300 and Hard 76, the two Table 4 cells) independent readout.
Adapted from readouts/e108/read108.py. Rules: EXP-108g sec. 1, 3, 4 and EXP-108h (EXP-108h changes only the stop line).
Written and frozen before any EXP-108g output existed. One real read per split: real mode refuses if read108g_<split>.json exists.

Splits are read independently (Hard may be read while Unseen still runs). Task order everywhere = sorted task ids
(the bootstrap with default_rng(0) depends on it). Denominators fixed: unseen300 = 300, hard76 = 76.
Clip rule as EXP-108: DONE exists AND the last rc line is 0 AND DONE names a best_video found exactly once under turn_*/.
Terminal gate (sec. 3: a cell is filled only when every task of its split is terminal); a task blocks the split if:
  no DONE or no rc line (not finished / crashed), DONE and the last rc disagree, last rc != 0, DONE unreadable,
  rc lines of the task spread over rc files whose order is unknown, no trace.json (or unreadable),
  a generate attempt of the counted trace with a non-empty `error` (attempt-level or generation.error),
  best_video named in DONE but found 0 times (recover, else sync loss: void and rerun) or more than once (stop, report),
  a clip without exactly one non-crashed m0.1.4 row and exactly one non-crashed g0.1 row,
  a hit of E108G_INFRA_RE (unset by default) in the counted trace's error strings (scope: every attempt key whose name
  contains "error", any depth outside planner.tool_calls, plus tool results of tools other than read_skill that look
  like errors, TOOL_ERR_RX below).
After the gate the only no-clip reasons left are best_video_empty (the method's own result, a fail) and nofit_wallclock.
Wall-clock rule (D-651 add. 33 and add. 34; added to this reader 2026-11-11, before any unseen300 score was read): a task
  that held one GPU alone for one full slot (>= 140 min from its claim to the stop) without finishing is terminal and a
  fail. It has no clip, so it is in Unmeas. (no_clip:nofit_wallclock); it is not rerun. Such tasks are named in
  E108G_NOFIT (jsonl from the runner's stop report, checked by research: task, split, held_min, stop_at,
  generator_calls_completed, and free fields). A listed task must be in the split, have held_min >= 140 and have no DONE; the
  list must equal the split's entries of <root>/queue/nofit/ when that directory exists. Loop statistics (Calls, turns,
  branches) are over the finished tasks; the nofit tasks are listed apart with the pass rate if all of them had passed.
  Calls of a nofit task (changed 2026-11-12, before any unseen300 score was read; D-651 add. 35): 1 for the text baseline, which
  the spec counts for every task, + generator_calls_completed (the runner's count of generate calls finished before the stop;
  it excludes the baseline). The truncated attempt is the one __lost_operatorstop_* archive stamped within 600 s after the row's
  stop_at (UTC, YYYY-MM-DDTHH:MM:SSZ; in the synthetic self-test also a partial trace left in sync/<task>/). It is the counted
  attempt: not a voided one, not by itself a rerun, and an error in it blocks the read like in any counted attempt. Also,
  1 + generator_calls_completed must equal the Calls of that trace (1 + its generate attempts). The Table 4 Calls cell is the
  mean over all tasks of the split, nofit tasks included.
Statuses are rebuilt from raw m0.1.4 + g0.1 rows (same rule as e108s_table.py) and reconciled with the runner's per_task.

usage (from this directory):
  E108G_DRY=1 python3 -I read108g.py    structure, bookkeeping, terminal gate, Ours reproduction; prints no NEWTON
                                         pass count, writes nothing; exit 0 only if every check passes, the split is
                                         terminal and its per_task exists (what the real read requires)
  E108G_SPLITS=hard76 python3 -I read108g.py | tee read108g_hard76_out.txt      the one real read of a split
  E108G_SELFTEST=1 python3 -I read108g.py    same code on EXP-108's finished 100 tasks (pseudo-split test100), output
                                         to E108G_TEST_OUT (default /tmp/srm_scratch/e108g_reader_test), compared with
                                         e108/read108.json; EXP-108's generate errors are reported there, not blocking.
                                         With E108G_SPLITS=unseen300/hard76 it refuses unless sync, run, score and
                                         per_task all lie under E108G_TEST_OUT (synthetic layouts only)
env: E108G_SPLITS (default unseen300,hard76), E108G_ROOT (default CK/EXP-108g; split s: <root>/<s>/sync, <root>/<s>/run,
  <root>/<s>/score), E108G_SYNC_<S> / E108G_RUN_<S> / E108G_SCORE_<S> (S = UNSEEN300, HARD76),
  E108G_PT (default exp/results/EXP-108g/per_task.jsonl; or unseen300=<path>,hard76=<path>; rows are picked by task id,
  their `split` labels are printed and must be one label per split), E108G_INFRA_RE (optional regex),
  E108G_NOFIT (optional jsonl, the wall-clock rule above). Self-test only: E108G_SYNC_TEST100 / E108G_RUN_TEST100 /
  E108G_SCORE_TEST100 / E108G_PT_TEST100 point test100 at a synthetic mirror under E108G_TEST_OUT.
per_task fields compared: task, m014_status, calls, turns, stopped_early, branch_counts, dropped_tail_frames, dropped_ref_images.
"""
import ast, collections, concurrent.futures, glob, hashlib, json, math, os, re, shutil, subprocess, sys
from datetime import datetime, timezone
from fractions import Fraction
import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
HERE = f"{PV}/readouts/readouts/e108g"
DRY = os.environ.get("E108G_DRY") == "1"
SELFTEST = os.environ.get("E108G_SELFTEST") == "1"
TEST_OUT = os.environ.get("E108G_TEST_OUT", "/tmp/srm_scratch/e108g_reader_test")
OUT_DIR = TEST_OUT if SELFTEST else HERE
ROOT = os.environ.get("E108G_ROOT", f"{CK}/EXP-108g")
PT_ENV = os.environ.get("E108G_PT", f"{PV}/exp/results/EXP-108g/per_task.jsonl")
INFRA_RE_S = os.environ.get("E108G_INFRA_RE") or None
INFRA_RE = re.compile(INFRA_RE_S) if INFRA_RE_S else None
NOFIT_ENV = os.environ.get("E108G_NOFIT") or None    # D-651 add. 33: jsonl of tasks stopped by the wall-clock rule (see the docstring)
NOFIT_MIN = 140.0                                    # minutes alone on one GPU, from the claim to the stop, without finishing
TOOL_ERR_RX = re.compile(r"(?i)\bfailed:|unknown tool|traceback|\berror\b|exception|timed? ?out|connection refused|\bHTTP\b")

# ---- pinned inputs, sha256 computed 2026-11-10 before any EXP-108g output
OURS_U = f"{PV}/exp/results/EXP-052/readout_052.json"
OURS_H36 = f"{PV}/exp/results/EXP-061/readout_20261104/scores/c2sel-restricted.jsonl"
OURS_H40 = f"{PV}/exp/results/EXP-061/readout_20261105/scores/t43hs-bf16-restricted.jsonl"
LIST_H36 = f"{CK}/EXP-061/c2sel/tasks_c2sel.txt"
LIST_H40 = f"{CK}/EXP-061/c2sel/tasks_t43hs.txt"
LIST = {"unseen300": f"{CK}/EXP-052/tasks_test3_order.txt", "hard76": f"{CK}/EXP-045t0/tasks_76.txt", "test100": f"{PV}/exp/queue/EXP-078_tasks.txt"}
PIN = {
    f"{PV}/srm/consts.py": "4ab429762af8fd21c1e7bd4eb1a8c89a56d16223002794a75fb44e50ec39e157",     # sha256 of the run version
    f"{PV}/srm/tolerance.py": "d1a44e634a05385a467494a4cab21750cc028ee6cb70282388f70e7c5bfca821",  # sha256 of the run version
    LIST["unseen300"]: "c48ef9003e3d403da6973cabbaced40199bcf12b76bb14c0cad41e6bce0ae237",
    LIST["hard76"]: "3e20d10f6090c9b57293631c3840e0e4b355e6a33b7c649d686ac0d1c5476b47",
    LIST["test100"]: "84672ddf1800f88c0c6e2019e21d389695683d3439f35df7aecff03488a4fe56",
    OURS_U: "fd0e6c16f69df7dfb3f278c1313337a075c4c918e72fb3fe30d2430818ec638b",
    OURS_H36: "32e024a0614148e506a45945c9010abc6c437ae49dff671119be70d2ef352526",
    OURS_H40: "14f16ec49d5fe2eab1b141828661d4809a4833480a17605c96314cfd8369479a",
    LIST_H36: "5223a56f54b3a399fd59edc1e44bd66ca06e1f26e41513a482ad4faa4bdb9998",
    LIST_H40: "afcbc3151626c9f86a1a7ebe8c56401d42688f5a4e1c5b0a7139c6c4c4ae90df",
}
OURS_PUBLISHED = {"unseen300": 259, "hard76": 50}   # Table 4 "Qwen3.5-397B + Ours": 86.3 = 259/300, 65.8 = 50/76
CATS_SHA = "c4aa336fd26a73774ff973aa4add6b5a43e485b5e646ea21ae6381a5e488fafd"   # json [ORDER, LABEL, RULES] of classify.py
RESTART8 = ["P1-test-0006", "P5-test-0030", "C3-test-0014", "P5-test-0020", "P2-test-0028", "P2-test-0029", "C3-test-0020", "C3-test-0018"]  # EXP-108 only

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
tid = lambda l: l.strip().rsplit("/", 1)[-1].removesuffix(".json")
C = collections.Counter
SELF_SHA = sha(os.path.abspath(__file__))
print(f"read108g.py sha256 {SELF_SHA}; mode {'DRY' if DRY else 'REAL'}{' SELFTEST' if SELFTEST else ''}; {datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}")

for p in (f"{PV}/srm/consts.py", f"{PV}/srm/tolerance.py"):
    if sha(p) != PIN[p]:
        print(f"warning: {p} differs from the run version of the scoring code (sha {sha(p)}); the copy in this package went through release clean-up, so a different sha256 is expected")
sys.path.insert(0, PV + "")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

# ---- the same category set as Table 4's Unmeas. breakdown
tree = ast.parse(open(f"{PV}/readouts/readouts/unmeas_reasons/classify.py").read())
V = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
     if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("ORDER", "LABEL", "RULES")}
ORDER, LABEL, RULES = V["ORDER"], V["LABEL"], V["RULES"]
if hashlib.sha256(json.dumps([ORDER, LABEL, RULES], sort_keys=True).encode()).hexdigest() != CATS_SHA:
    sys.exit("refusing: the Unmeas. categories in unmeas_reasons/classify.py changed")


def cat_of_reason(s):
    return next((c for c, rx in RULES if re.search(rx, str(s or ""))), "other")


def classify(rec, phen):
    q = rec.get("quantities") or {}
    rs = [str((q.get(n) or {}).get("reason") or (q.get(n) or {}).get("status") or "missing")
          for n in PRIMARY[phen] if (q.get(n) or {}).get("status") != "ok"]
    cats = {cat_of_reason(r) for r in rs}
    return next((c for c in ORDER if c in cats), None), rs


def half_up(x):
    """one decimal, half away from zero, exact (x a Fraction or a float in percent)"""
    x = Fraction(x)
    k = math.floor(abs(x) * 10 + Fraction(1, 2))
    return f"{'-' if x < 0 and k else ''}{k // 10}.{k % 10}"


def boot(v):
    """task bootstrap, 10,000 draws, default_rng(0), 95 % percentile; on integer sums so that an endpoint exactly 0 is exact.
    Same draws as read108.py's boot (rng.integers(0, n, (10000, n)))."""
    v = np.asarray(v, np.int64)
    n = len(v)
    s = v[np.random.default_rng(0).integers(0, n, (10000, n))].sum(1)
    lo, hi = np.percentile(s, [2.5, 97.5])
    return float(lo), float(hi)


def pct(k, n):
    return float(Fraction(100 * k) / n) if isinstance(k, int) else 100.0 * k / n


def rate_block(k, n, ci):
    lo, hi = ci
    return dict(n=n, k=int(k), rate=pct(int(k), n), rate_half_up=half_up(Fraction(100 * int(k), n)),
                ci95=[100 * lo / n, 100 * hi / n], ci95_half_up=[half_up(Fraction(100 * Fraction(lo)) / n), half_up(Fraction(100 * Fraction(hi)) / n)])


def fmt(b):
    return f"{b['k']}/{b['n']} = {b['rate']!r} % (half-up {b['rate_half_up']}); 95 % CI {b['ci95'][0]!r} to {b['ci95'][1]!r} (half-up {b['ci95_half_up'][0]} to {b['ci95_half_up'][1]})"


def trace_of(d_):
    """counted (or voided) attempt in directory d_: loop statistics + error strings; (None, why) if no readable trace"""
    p = f"{d_}/trace.json"
    if not os.path.exists(p):
        return None, "no trace.json"
    try:
        d = json.load(open(p))
    except Exception as e:  # noqa: BLE001
        return None, f"trace.json unreadable: {str(e)[:120]}"
    A = d.get("attempts") or []
    G = [a for a in A if a.get("kind") == "generate"]
    br = C()
    r = dict(turns=len(A), n_gen=len(G), n_gen_video=0, tail_i2v=0, tail_with_ref=0, last_only=0, dropped_img=0, ids={}, stop=False, stop_reason=None)
    for a in G:
        c, g, v = a.get("condition") or {}, a.get("generation") or {}, a.get("verifier") or {}
        b = "sim_depth" if c.get("ref_video") else ("i2v_frame" if c.get("first_frame") or c.get("last_frame") else "t2v_text")
        br[b] += 1
        r["n_gen_video"] += bool(g.get("video_path"))
        if b == "i2v_frame" and c.get("first_frame") and c.get("last_frame"):
            r["tail_i2v"] += 1
        if b == "i2v_frame" and c.get("last_frame") and not c.get("first_frame"):
            r["last_only"] += 1
        if b == "sim_depth" and c.get("last_frame"):
            r["tail_with_ref"] += 1
        r["dropped_img"] += len(g.get("dropped_appearance_images") or [])
        r["dropped_img_sim"] = r.get("dropped_img_sim", 0) + (len(g.get("dropped_appearance_images") or []) if b == "sim_depth" else 0)  # e108s_table's definition
        if g.get("video_path"):
            r["ids"][os.path.basename(g["video_path"]).split(".")[0]] = b
        r["stop"] = r["stop"] or bool(v.get("stop"))
        r["stop_reason"] = v.get("stop_reason") or r["stop_reason"]
    pcs = [(a.get("turn"), bool(((a.get("verifier") or {}).get("pre_check") or {}).get("reasonable"))) for a in A if a.get("kind") == "condition"]
    r["n_cond"], r["n_rej"] = len(pcs), sum(not ok for _, ok in pcs)
    r["first_ok"] = next((tn for tn, ok in pcs if ok), None)
    r["branch"] = dict(br)
    r["calls"] = 1 + len(G)
    bt = None
    if os.path.exists(f"{d_}/DONE"):
        try:
            bt = json.load(open(f"{d_}/DONE")).get("best_turn")
        except Exception:  # noqa: BLE001
            bt = None
    r["best_is_generate"] = any(a.get("turn") == bt for a in G)
    r["best_turn"], r["trace_best"] = bt, os.path.basename(d.get("best_video") or "")
    errs = []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "tool_calls":
                    continue
                pp = f"{path}.{k}" if path else k
                if re.search("error", k, re.I) and v not in (None, "", [], {}, False):
                    errs.append(dict(src=pp, text=str(v)))
                walk(v, pp)
        elif isinstance(o, list):
            for x in o:
                walk(x, path)

    for a in A:
        e0 = len(errs)
        walk(a, "")
        for tc in (a.get("planner") or {}).get("tool_calls") or []:
            res = str(tc.get("result") or "")
            if tc.get("tool") != "read_skill" and TOOL_ERR_RX.search(res):
                errs.append(dict(src=f"tool:{tc.get('tool')}", text=res))
        for x in errs[e0:]:
            x.update(turn=a.get("turn"), kind=a.get("kind"))
    r["errs"] = errs
    r["gen_err"] = [x for x in errs if x["kind"] == "generate" and x["src"] in ("error", "generation.error") and str(x["text"]).strip()]
    r["infra"] = [x for x in errs if INFRA_RE and INFRA_RE.search(str(x["text"]))]
    return r, None


def norm_err(s):
    s = (str(s).strip().splitlines() or [""])[0]
    s = re.sub(r"/\S+", "<path>", s)
    s = re.sub(r"\b0x[0-9a-fA-F]+\b|\b[0-9a-f]{8,}\b", "<hex>", s)
    s = re.sub(r"\d+(\.\d+)?", "<n>", s)
    return s[:110]


def rc_key(f):
    b = os.path.basename(f)
    m = re.fullmatch(r"task_rc_summary_s(\d+)\.txt", b)
    return (0, 0, b) if b == "task_rc_summary.txt" else ((1, int(m[1]), b) if m else (2, 0, b))


def pt_for(s):
    if "=" in PT_ENV:
        return dict(kv.split("=", 1) for kv in PT_ENV.split(",") if kv.strip()).get(s)
    return PT_ENV


def cfg_of(s):
    if s == "test100":
        E = f"{CK}/EXP-108"
        g = lambda k, d: os.environ.get(f"E108G_{k}_TEST100") or d   # overrides: synthetic mirrors under E108G_TEST_OUT only (checked in main)
        return dict(name=s, N=100, sync=g("SYNC", f"{E}/sync"), run=g("RUN", f"{E}/run/full100"), score=g("SCORE", f"{E}/run/score"),
                    pt=g("PT", f"{E}/run/score/table/per_task.jsonl"), restart=RESTART8, block_soft=False)
    S = s.upper()
    return dict(name=s, N={"unseen300": 300, "hard76": 76}[s], sync=os.environ.get(f"E108G_SYNC_{S}", f"{ROOT}/{s}/sync"),
                run=os.environ.get(f"E108G_RUN_{S}", f"{ROOT}/{s}/run"), score=os.environ.get(f"E108G_SCORE_{S}", f"{ROOT}/{s}/score"),
                pt=pt_for(s), restart=[], block_soft=True)


class Abort(Exception):
    pass


def route_log(rl, T, TR, fail):
    """second source for branches (partial by construction); a mismatch is a failed check, as in read108.py"""
    if not rl:
        print("  branch second source: no route log under run/routelog, skipped")
        return
    route = {r["id"]: r["branch"] for f in rl for r in jl(f)}
    MAP = {"sim_depth": "control", "i2v_frame": "i2v", "t2v_text": "t2v"}
    hit, mis = 0, []
    for t in T:
        for vid, b in ((TR[t] or {}).get("ids") or {}).items():
            if vid in route:
                hit += 1
                if route[vid] != MAP[b]:
                    mis.append((t, vid, b, route[vid]))
    n_all = sum(len((TR[t] or {}).get("ids") or {}) for t in T)
    print(f"  branch second source: {hit}/{n_all} generated clips found in {len(rl)} route log(s), mismatches {len(mis)} {mis[:5]}")
    if mis:
        fail.append("route log branch mismatch")


def discard_log(RUN, T, TR, hist):
    """second source for dropped images: per-node mirror of the task's last run (description only)"""
    disc, n_disc = 0, 0
    for t in T:
        if not hist.get(t):
            continue
        sh = re.search(r"_(s\d+)\.txt$", hist[t][-1]["file"])
        cands = glob.glob(f"{glob.escape(RUN)}/*node_tmp_mirror*/{glob.escape(t)}/discard_log.jsonl")
        pick = [c for c in cands if os.path.basename(os.path.dirname(os.path.dirname(c))).endswith("node_tmp_mirror" + ("_" + sh[1] if sh else ""))]
        if len(pick) == 1:
            n_disc += 1
            disc += sum(int(r.get("n") or 0) for r in jl(pick[0]) if r.get("kind") == "extra_reference_image")
    print(f"  dropped reference images: trace sum (all branches) {sum((TR[t] or {}).get('dropped_img', 0) for t in T)}; discard_log sum {disc} over {n_disc} tasks with a mirror log (a task with nothing dropped may have no log)")


def ours_of(s, T, check):
    """Ours per-task pass (Table 4 'Qwen3.5-397B + Ours' row's own sources). Returns dict or None (paired difference skipped)."""
    if s == "test100":
        print("  Ours: none for the EXP-108 self-test split (comparison skipped)")
        return None
    files = [OURS_U] if s == "unseen300" else [OURS_H36, OURS_H40, LIST_H36, LIST_H40]
    for p in files:
        h = sha(p)
        check(f"Ours input sha256 pinned: {os.path.relpath(p, PV) if p.startswith(PV) else p}", h == PIN[p], h)
        if h != PIN[p]:
            raise Abort(f"pinned Ours input changed: {p} (restore it; refusing so the one read keeps its paired difference)")
    if s == "unseen300":
        d = json.load(open(OURS_U))["per_task_pass"]
        o, a = d["order"], d["A_locked"]
        if not (len(o) == len(set(o)) == len(a) == 300 and set(a) <= {0, 1}):
            print(f"  Ours unseen300 NOT REPRODUCED: order/A_locked malformed; paired difference skipped")
            return None
        y = {t: int(v) for t, v in zip(o, a)}
    else:
        S36 = [tid(l) for l in open(LIST_H36) if l.strip()]
        T40 = [tid(l) for l in open(LIST_H40) if l.strip()]
        y = {}
        for path, tasks in ((OURS_H36, S36), (OURS_H40, T40)):   # = e61_readout_bf16.py per_task() + row "R9 (bf16)" pass
            by = collections.defaultdict(list)
            for r in jl(path):
                by[r["task_id"]].append(r)
            miss, dup = [t for t in tasks if t not in by], [t for t in tasks if len(by.get(t, [])) > 1]
            if miss or dup:
                print(f"  Ours hard76 NOT REPRODUCED: {os.path.basename(path)} missing {miss[:4]} dup {dup[:4]}; paired difference skipped")
                return None
            y.update({t: int(bool(by[t][0]["pass"])) for t in tasks})
        if len(y) != 76:
            print(f"  Ours hard76 NOT REPRODUCED: {len(y)} tasks; paired difference skipped")
            return None
    n, want = sum(y.values()), OURS_PUBLISHED[s]
    if n != want or set(y) != set(T):
        print(f"  Ours {s} NOT REPRODUCED: {n} (published {want}), id set equal to the split: {set(y) == set(T)}; paired difference skipped")
        return None
    print(f"  Ours {s} reproduced: {n}/{len(T)} (published {want}/{len(T)}), id set = split task ids")
    return y


def read_split(cfg):
    s, N, SYNC, RUN, SCORE = cfg["name"], cfg["N"], cfg["sync"], cfg["run"], cfg["score"]
    MD = f"{SCORE}/measure"
    fail = []

    def check(name, ok, detail=""):
        print(f"  {'ok  ' if ok else 'FAIL'} {name}{(' : ' + str(detail)) if detail != '' else ''}")
        if not ok:
            fail.append(name)

    print(f"\n######## split {s} (N = {N})\n  sync {SYNC}\n  run {RUN}\n  score {SCORE}\n  per_task {cfg['pt']}\n  E108G_INFRA_RE {INFRA_RE_S!r}")
    # ---- tasks and hidden references
    h = sha(LIST[s])
    check(f"task list sha256 pinned ({LIST[s]})", h == PIN[LIST[s]], h)
    if fail:
        raise Abort("task list changed")
    paths = [l.strip() for l in open(LIST[s]) if l.strip()]
    T = sorted(tid(p) for p in paths)
    if len(T) != N or len(set(T)) != N:
        raise Abort(f"task list has {len(T)} lines, {len(set(T))} distinct, want {N}")
    Tset = set(T)
    HID = {}
    for p in paths:
        if p.count("/visible/") != 1:
            raise Abort(f"task path without exactly one /visible/: {p}")
        hp = p.replace("/visible/", "/hidden/")
        if not os.path.exists(hp):
            raise Abort(f"hidden reference missing: {hp}")
        HID[tid(p)] = json.load(open(hp))
    bad = [t for t in T if HID[t].get("phenomenon") not in PRIMARY
           or any(n not in (HID[t].get("key_quantities") or {}) for n in PRIMARY.get(HID[t].get("phenomenon"), []))]
    check(f"{N} hidden references found; phenomena in PRIMARY; primary key_quantities present", not bad, bad[:6])
    print(f"  families {dict(sorted(C(t[:2] for t in T).items()))}; phenomena {dict(C(HID[t]['phenomenon'] for t in T))}")
    OURS = ours_of(s, T, check)

    # ---- wall-clock rule (D-651 add. 33): tasks stopped after one full slot alone on a GPU are terminal fails (see the docstring)
    NOFIT = {}
    if NOFIT_ENV:
        if not os.path.exists(NOFIT_ENV):
            raise Abort(f"E108G_NOFIT {NOFIT_ENV} not found")
        nrows = [r for r in jl(NOFIT_ENV) if r.get("split") == s]
        dup = sorted(t for t, n in C(r.get("task") for r in nrows).items() if n > 1)
        outside = sorted(str(r.get("task")) for r in nrows if r.get("task") not in Tset)
        short = sorted(str(r.get("task")) for r in nrows
                       if isinstance(r.get("held_min"), bool) or not isinstance(r.get("held_min"), (int, float)) or r["held_min"] < NOFIT_MIN)
        check(f"nofit list {NOFIT_ENV} (sha256 {sha(NOFIT_ENV)}): {len(nrows)} rows for this split; no duplicate, every task in the split, held_min >= {NOFIT_MIN:g}",
              not (dup or outside or short), dict(duplicate=dup, outside=outside, short=short))
        NOFIT = {r["task"]: r for r in nrows if r.get("task") in Tset}
    qn = f"{ROOT}/queue/nofit"
    if not SELFTEST and os.path.isdir(qn):
        inq = sorted(set(os.listdir(qn)) & Tset)
        check(f"nofit list = this split's entries of {qn}", inq == sorted(NOFIT), dict(queue_only=sorted(set(inq) - set(NOFIT)), list_only=sorted(set(NOFIT) - set(inq))))
    print(f"  wall-clock rule: {len(NOFIT)} listed task(s) {sorted(NOFIT)}")

    # ---- rc: last line wins; base file, then _s<N> by N, then other names (order across those is unknown)
    rc_files = sorted(glob.glob(f"{glob.escape(RUN)}/task_rc_summary*.txt"), key=rc_key)
    hist, unknown = collections.defaultdict(list), C()
    for f in rc_files:
        for l in open(f):
            m = re.match(r"\s*(\S+)\s.*?\brc=(-?\d+)", l)
            if not m:
                continue
            if m[1] not in Tset:
                unknown[m[1]] += 1
                continue
            e = re.search(r"elapsed_s=(\d+)", l)
            hist[m[1]].append(dict(file=os.path.basename(f), rc=int(m[2]), elapsed_s=int(e[1]) if e else None))
    rc = {t: v[-1]["rc"] for t, v in hist.items()}
    nonstd = {os.path.basename(f) for f in rc_files if rc_key(f)[0] == 2}
    amb = [t for t in T if len({x["file"] for x in hist.get(t, [])}) > 1 and {x["file"] for x in hist[t]} & nonstd]
    print(f"== rc: {len(rc_files)} files {[os.path.basename(f) for f in rc_files]}; tasks with an rc line {len(rc)}/{N}; lines for ids outside the split {sum(unknown.values())} {list(unknown)[:4]}")

    # ---- clip rule and the gate's run-side reasons
    BLOCK = collections.defaultdict(list)
    CL = {}
    for t in T:
        dn, r = f"{SYNC}/{t}/DONE", rc.get(t)
        if t in amb:
            BLOCK[t].append("rc lines in several rc files, one not named task_rc_summary[_sN].txt: last line unknown")
        if t in NOFIT:
            if os.path.exists(dn):
                CL[t] = (None, "nofit_has_done")
                BLOCK[t].append("listed as nofit but DONE exists: a finished task is read as finished (fix the list)")
            else:
                CL[t] = (None, "nofit_wallclock")
            continue
        if not os.path.exists(dn):
            CL[t] = (None, "no_done")
            BLOCK[t].append("not finished: no DONE, no rc line" if r is None else
                            ("DONE and rc disagree: rc=0 without DONE" if r == 0 else f"crashed: no DONE, last rc={r} (void and rerun)"))
            continue
        if r is None:
            CL[t] = (None, "rc_missing")
            BLOCK[t].append("DONE and rc disagree: DONE without an rc line")
            continue
        if r != 0:
            CL[t] = (None, f"rc={r}")
            BLOCK[t].append(f"DONE and rc disagree: DONE but last rc={r}")
            continue
        try:
            bv = json.load(open(dn)).get("best_video")
        except Exception as e:  # noqa: BLE001
            CL[t] = (None, "done_unreadable")
            BLOCK[t].append(f"DONE unreadable: {str(e)[:80]}")
            continue
        if not bv:
            CL[t] = (None, "best_video_empty")
            continue
        hits = glob.glob(f"{glob.escape(SYNC)}/{glob.escape(t)}/turn_*/{glob.escape(os.path.basename(bv))}")
        CL[t] = (hits[0], None) if len(hits) == 1 else (None, f"best_video_hits={len(hits)}")
        if len(hits) == 0:
            BLOCK[t].append("best_video named in DONE but not under turn_*/ (recover from node/mirror, else sync loss: void and rerun)")
        elif len(hits) > 1:
            BLOCK[t].append(f"best_video matches {len(hits)} files: stop and report")
    HAS = [t for t in T if CL[t][0]]
    print(f"== clips: {len(HAS)}/{N}; no clip: {dict(C(CL[t][1] for t in T if not CL[t][0]))}")

    # ---- traces (counted attempt = sync/<task>/)
    NF = sorted(t for t in NOFIT if CL[t][1] == "nofit_wallclock")   # terminal by the wall-clock rule
    TF = [t for t in T if t not in NF]                                # finished tasks: the loop statistics are over these
    TR = {}
    for t in T:
        TR[t], why = trace_of(f"{SYNC}/{t}")
        if why and t not in NF:
            BLOCK[t].append(why)
    print("== bookkeeping")
    # nofit tasks: the truncated attempt is the counted attempt. It is the one __lost_operatorstop_* archive written after the
    # row's stop_at, else a partial trace left in sync/<task>/ (the synthetic self-test layout).
    NOFIT_ARCH_S = 600   # the runner archives the stopped attempt about a minute after stop_at
    NFT, NFA, nf_amb, nf_badstop = {}, {}, [], []
    for t in NF:
        try:
            t0 = datetime.strptime(str(NOFIT[t].get("stop_at")), "%Y-%m-%dT%H:%M:%SZ")   # UTC, this exact form only
        except ValueError:
            t0 = None
            nf_badstop.append(t)
        ds = []
        for d in sorted(glob.glob(f"{glob.escape(SYNC)}/{glob.escape(t)}__lost_operatorstop_*")):
            try:
                gap = (datetime.strptime(os.path.basename(d).rsplit("__lost_operatorstop_", 1)[1], "%Y-%m-%dT%H%M%SZ") - t0).total_seconds() if t0 else None
            except ValueError:
                gap = None
            if gap is not None and 0 <= gap <= NOFIT_ARCH_S:
                ds.append(d)
        if len(ds) == 1:
            NFA[t] = os.path.basename(ds[0])
            NFT[t] = trace_of(ds[0])[0]
        elif len(ds) > 1:
            nf_amb.append(t)
        elif SELFTEST and TR[t]:   # synthetic layout only; a real split has no sync/<task>/ for a nofit task
            NFT[t] = TR[t]
    if NF:
        isk = lambda v: isinstance(v, int) and not isinstance(v, bool)
        nfx = {t: (NOFIT[t].get("generator_calls_completed"), NFT[t]["calls"] if NFT.get(t) else None) for t in NF}
        print(f"  nofit truncated attempts: archive {NFA}; partial trace in sync/<task>/ {[t for t in NF if t not in NFA and NFT.get(t)]}; (generator_calls_completed, Calls of the truncated trace) {nfx}")
        check("nofit: stop_at reads as YYYY-MM-DDTHH:MM:SSZ for every listed task", not nf_badstop, nf_badstop)
        check(f"nofit: at most one __lost_operatorstop_* archive in the {NOFIT_ARCH_S} s after stop_at per listed task", not nf_amb, nf_amb)
        bad = {t: v for t, v in nfx.items() if isk(v[0]) and v[1] is not None and 1 + v[0] != v[1]}
        check("nofit: 1 + generator_calls_completed = Calls of the truncated trace (baseline + its generate attempts)", not bad, bad)
        bad = sorted(t for t, v in nfx.items() if not isk(v[0]) or v[1] is None)
        check("nofit: every listed task has generator_calls_completed and a truncated trace to check it against", not bad, bad)
    check("every clip task has trace.json", all(TR[t] for t in HAS))
    bad = [t for t in HAS if TR[t] and os.path.basename(json.load(open(f"{SYNC}/{t}/DONE"))["best_video"]) != TR[t]["trace_best"]]
    check("DONE best_video basename = trace best_video basename", not bad, bad[:8])
    bad = [t for t in HAS if TR[t] and json.load(open(f"{SYNC}/{t}/DONE")).get("turns") != TR[t]["turns"]]
    check("DONE turns = len(attempts)", not bad, bad[:8])
    bad = [t for t in HAS if TR[t] and not TR[t]["best_is_generate"]]
    check("best_turn is a generate attempt", not bad, bad[:8])

    # error strings of the counted traces: inventory (for sec. 3's fault / method classification) and the gate
    inv, inv_t = C(), collections.defaultdict(set)
    soft, nf_notes = [], []
    TRX = lambda t: NFT.get(t) if t in NF else TR[t]   # the counted attempt's trace
    for t in T:
        for x in (TRX(t) or {}).get("errs", []):
            k = (x["kind"], x["src"], norm_err(x["text"]))
            inv[k] += 1
            inv_t[k].add(t)
        for x in (TRX(t) or {}).get("gen_err", []):
            why = f"generate attempt turn {x['turn']} has error: {str(x['text'])[:100]}"
            (nf_notes.append((t, why)) if t in NF else None, BLOCK[t].append(why) if cfg["block_soft"] else soft.append((t, why)))
        for x in (TRX(t) or {}).get("infra", []):
            why = f"E108G_INFRA_RE hit, turn {x['turn']} {x['src']}: {str(x['text'])[:100]}"
            (nf_notes.append((t, why)) if t in NF else None, BLOCK[t].append(why) if cfg["block_soft"] else soft.append((t, why)))
    print(f"  error strings in the counted traces: {sum(inv.values())} in {len(set().union(*inv_t.values())) if inv_t else 0} tasks (kind, source, normalised first line: count, tasks)")
    for k, v in inv.most_common(25):
        print(f"    {v:4d} {k} tasks {len(inv_t[k])} {sorted(inv_t[k])[:4]}")
    if soft:
        print(f"  reported, not blocking in this self-test (a real split would block): {soft}")
    if NF:
        print(f"  nofit tasks: truncated trace readable {[t for t in NF if NFT.get(t)]}; errors in their truncated traces (they block a real split like those of any counted attempt: such a fault voids the attempt) {nf_notes}")

    # second source for branches, when a route log exists
    rl = sorted(glob.glob(f"{glob.escape(RUN)}/routelog/seedance_tasks.jsonl*"))
    try:
        route_log(rl, T, TR, fail)
    except Exception as e:  # noqa: BLE001
        print(f"  branch second source: NOT RUN ({type(e).__name__}: {str(e)[:100]})")
    try:
        discard_log(RUN, T, TR, hist)
    except Exception as e:  # noqa: BLE001
        print(f"  dropped reference images, discard_log second source: NOT RUN ({type(e).__name__}: {str(e)[:100]})")
    print(f"  dropped reference images, sim_depth attempts only (e108s_table's per_task definition): {sum((TR[t] or {}).get('dropped_img_sim', 0) for t in T)}")

    # ---- rerun groups and voided attempts (__lost_* archives)
    # a nofit task's truncated attempt is its counted attempt: not a voided one, and not by itself a reason to list the task as a rerun
    arch_void = lambda t: [d for d in sorted(glob.glob(f"{glob.escape(SYNC)}/{glob.escape(t)}__lost_*")) if os.path.basename(d) != NFA.get(t)]
    LOST = [t for t in T if arch_void(t)]
    other_arch = C(os.path.basename(d).split("__", 1)[1] for t in T for d in glob.glob(f"{glob.escape(SYNC)}/{glob.escape(t)}__*")
                   if not os.path.basename(d).split("__", 1)[1].startswith("lost_"))
    MULTI = [t for t in T if len(hist.get(t, [])) > 1]
    RESTART = list(cfg["restart"])
    RERUN = sorted(set(RESTART) | set(LOST) | set(MULTI))
    VOID = {}
    for t in LOST:
        for d in arch_void(t):
            r_, why = trace_of(d)
            VOID[os.path.basename(d)] = r_["calls"] if r_ else None
    void_no_trace = [k for k, v in VOID.items() if v is None]
    print(f"  rerun groups: manual restart {len(RESTART)}; has __lost_* archive {len(LOST)} {LOST}; more than one rc line {len(MULTI)}; union {len(RERUN)}; "
          f"last rc file {dict(C(hist[t][-1]['file'] for t in T if hist.get(t)))}")
    print(f"  voided attempts (__lost_* dirs) {len(VOID)}, without trace.json {len(void_no_trace)} {void_no_trace[:6]}; other archive suffixes (not counted as voided) {dict(other_arch)}")
    HT0 = [t for t in T if TR[t]]
    EMPTY = [t for t in T if CL[t][1] == "best_video_empty"]
    print(f"  pre-check: {sum(TR[t]['n_cond'] for t in HT0)} condition attempts, {sum(TR[t]['n_rej'] for t in HT0)} rejected; first approved turn "
          f"{sorted(C(TR[t]['first_ok'] for t in HT0).items(), key=lambda x: (x[0] is None, x[0] or 0))}")
    print(f"  best_video empty {len(EMPTY)}: of these, no generate attempt at all {sum(TR[t]['n_gen'] == 0 for t in EMPTY if TR[t])}; rejections {sorted(C(TR[t]['n_rej'] for t in EMPTY if TR[t]).items())}")

    # ---- measure rows (m0.1.4 + g0.1)
    def rows(name):
        d, files = collections.defaultdict(list), sorted(glob.glob(f"{glob.escape(MD)}/{name}_rs_*.jsonl"))
        for f in files:
            for r in jl(f):
                d[r["video_id"]].append(r)
        return d, files

    (M, mf), (G, gf) = rows("m014"), rows("gate")
    print(f"== measure rows: m014 {len(M)} ids in {len(mf)} files, gate {len(G)} ids in {len(gf)} files (score dir {SCORE})")
    want = {f"{t}::rs" for t in HAS}
    for nm, D_, ver_key, ver in (("m014", M, "measure_version", "m0.1.4"), ("gate", G, "gate_version", "g0.1")):
        check(f"{nm}: each video_id exactly one row", all(len(v) == 1 for v in D_.values()), [k for k, v in D_.items() if len(v) > 1][:6])
        check(f"{nm}: row set = clip set", set(D_) == want, sorted(set(D_) ^ want)[:6])
        err = [k for k, v in D_.items() if any(x.get("error") for x in v)]
        check(f"{nm}: no crashed measurement row", not err, err[:6])
        vs = C(str(x.get(ver_key)) for v in D_.values() for x in v)
        check(f"{nm}: one version, {ver}", set(vs) <= {ver}, dict(vs))
    print(f"    m014 fps field {dict(C(str(v[0].get('fps')) for v in M.values()))} (EXP-108 full: absent); gate fps {dict(C(str(v[0].get('fps')) for v in G.values()))}")
    for t in HAS:
        vid = f"{t}::rs"
        for nm, D_ in (("m014", M), ("gate", G)):
            if len(D_.get(vid, [])) != 1:
                BLOCK[t].append(f"{nm} rows for the clip: {len(D_.get(vid, []))} (scoring incomplete: fill scoring only)")
            elif D_[vid][0].get("error"):
                BLOCK[t].append(f"{nm} row crashed: {str(D_[vid][0]['error'])[:80]}")
    ra = {t: glob.glob(f"{glob.escape(SCORE)}/rs/{glob.escape(t)}__*") for t in HAS}
    check("rs archive: exactly one encode per clip", all(len(v) == 1 for v in ra.values()), [t for t, v in ra.items() if len(v) != 1][:6])
    badb = [t for t, v in ra.items() if len(v) == 1 and not os.path.basename(v[0]).endswith(os.path.basename(CL[t][0]))]
    check("rs archive: encode basename = delivered best_video", not badb, badb[:6])
    if shutil.which("ffprobe"):
        def probe(p):
            o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
                                "-of", "json", p], capture_output=True, text=True).stdout
            st = (json.loads(o or "{}").get("streams") or [{}])[0]
            return (st.get("width"), st.get("height"), int(st.get("nb_read_frames") or 0), st.get("r_frame_rate"))
        one = {t: v[0] for t, v in ra.items() if len(v) == 1}
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            got = dict(zip(one, ex.map(probe, one.values())))
        pb = [(t, g) for t, g in got.items() if g != (832, 480, 81, "16/1")]
        check(f"rs archive: 832x480, 81 frames, 16 fps ({len(got)} probed)", not pb, pb[:4])
    else:
        check("rs archive: ffprobe NOT RUN (no ffprobe on PATH)", False)

    # ---- statuses, rebuilt from the raw rows (rule of e108s_table.py)
    def status(t):
        if not CL[t][0]:
            return "no_clip"
        vid = f"{t}::rs"
        if vid not in M:
            return "no_row"
        r, h = M[vid][0], HID[t]
        q = r.get("quantities") or {}
        Nq = PRIMARY[h["phenomenon"]]
        if not all((q.get(n) or {}).get("status") == "ok" for n in Nq):
            return "unmeasurable"
        ok = all(within(n, q[n]["value"], h["key_quantities"][n]) for n in Nq)
        if not (G.get(vid) and G[vid][0].get("pass")):
            return "gate_fail"
        return "pass" if ok else "measure_fail"

    ST = {t: status(t) for t in T}

    # ---- reconcile with the runner's per_task table
    PT = cfg["pt"]
    terminal_pt = True
    if PT and os.path.exists(PT):
        prow = [r for r in jl(PT) if r.get("task") in Tset]
        P = {r["task"]: r for r in prow}
        check(f"per_task: one row per task of the split", len(prow) == N and set(P) == Tset, f"{len(prow)} rows, {len(P)} tasks")
        lab = C(str(r.get("split")) for r in prow)
        check("per_task: one split label for this split's rows", len(lab) == 1, dict(lab))
        mm = C()
        for t in T:
            p, tr_ = P.get(t) or {}, TR[t]
            if p.get("m014_status") != ST[t]:
                mm["m014_status"] += 1
            if tr_:
                for k_mine, k_pt in (("calls", "calls"), ("turns", "turns"), ("stop", "stopped_early")):
                    if tr_[k_mine] != p.get(k_pt):
                        mm[k_pt] += 1
                if {k: v for k, v in (p.get("branch_counts") or {}).items() if v} != tr_["branch"]:
                    mm["branch_counts"] += 1
                if p.get("dropped_tail_frames") != tr_["tail_i2v"]:
                    mm["dropped_tail_frames"] += 1
                if p.get("dropped_ref_images") != tr_.get("dropped_img_sim", 0):   # e108s_table counts sim_depth attempts only
                    mm["dropped_ref_images"] += 1
        check("per_task reconciles with this recomputation", not mm, dict(mm))
    elif DRY:
        print(f"  per_task reconciliation skipped in DRY: {PT} not found (not ready: the real read needs it)")
        terminal_pt = False
    else:
        check(f"per_task exists ({PT})", False)

    # ---- the terminal gate
    terminal = not BLOCK
    print(f"== terminal gate: {'YES, every task terminal' if terminal else f'NO, {len(BLOCK)} of {N} tasks block the split'}")
    if not terminal:
        why = C(re.sub(r"\b\d+\b", "#", w.split(":")[0]) for v in BLOCK.values() for w in v)
        print(f"   by reason: {dict(why)}")
        for t in sorted(BLOCK)[:60]:
            print(f"   {t}: {'; '.join(BLOCK[t])}; rc history {hist.get(t)}")
        if len(BLOCK) > 60:
            print(f"   ... {len(BLOCK) - 60} more")
    left = C(CL[t][1] for t in T if not CL[t][0] and t not in BLOCK)
    check("after the gate the only no-clip reasons are best_video_empty and nofit_wallclock", set(left) <= {"best_video_empty", "nofit_wallclock"}, dict(left))

    if DRY:
        print(f"\nDRY {s}: no outcome printed, nothing written. failed checks {fail}; terminal {terminal}; per_task present {terminal_pt}")
        return not fail and terminal and terminal_pt
    if fail or not terminal:
        print(f"\n{s}: NOT READ (failed checks {fail}; terminal {terminal}). No pass count printed, nothing written.")
        return False

    # ---- the one real read of this split: compute, then print, then write
    out = dict(split=s, N=N, selftest=SELFTEST, script_sha256=SELF_SHA, read_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               sync=SYNC, run=RUN, score=SCORE, per_task=PT, infra_re=INFRA_RE_S, tool_err_rx=TOOL_ERR_RX.pattern,
               pins={os.path.relpath(k, PV) if k.startswith(PV) else k: v for k, v in PIN.items()}, task_order="sorted task ids")
    x = np.array([int(ST[t] == "pass") for t in T])
    out["pass"] = rate_block(int(x.sum()), N, boot(x))
    sc = C(ST[t] for t in T)
    out["status_m014"] = dict(sc)
    cat, per = C(), []
    for t in T:
        if ST[t] == "no_clip":
            c_ = "no_clip"
            cat[f"no_clip:{CL[t][1]}"] += 1
        elif ST[t] == "unmeasurable":
            c_, _ = classify(M[f"{t}::rs"][0], HID[t]["phenomenon"])
            assert c_, t
            cat[c_] += 1
        else:
            continue
        per.append(dict(ruler="m014", task=t, category=c_))
    nu = sum(cat.values())
    out["unmeas"] = dict(k=nu, n=N, rate=pct(nu, N), rate_half_up=half_up(Fraction(100 * nu, N)), by_reason=dict(cat),
                         unmeasurable_with_gate_pass=sum(ST[t] == "unmeasurable" and bool(G.get(f"{t}::rs") and G[f"{t}::rs"][0].get("pass")) for t in T))
    out["unmeas_per_task"] = per
    calls = [TR[t]["calls"] for t in TF]
    RT = [t for t in T if t not in RERUN]
    RTF = [t for t in RT if t not in NF]
    tot = C()
    for t in TF:
        tot.update(TR[t]["branch"])
    vsum = sum(v for v in VOID.values() if v is not None)
    out["loop"] = dict(calls_mean=float(np.mean(calls)), calls_total_counted=int(sum(calls)), calls_mean_excl_reruns=float(np.mean([TR[t]["calls"] for t in RTF])) if RTF else None,
                       calls_total_incl_voided=int(sum(calls) + vsum), voided_attempts=len(VOID), voided_without_trace=void_no_trace,
                       calls_total_incl_voided_is_lower_bound=bool(void_no_trace), voided_generate_calls=int(vsum - sum(1 for v in VOID.values() if v is not None)),
                       calls_dist=sorted(C(calls).items()), turns_mean=float(np.mean([TR[t]["turns"] for t in TF])), turns_dist=sorted(C(TR[t]["turns"] for t in TF).items()),
                       stopped_early=float(np.mean([TR[t]["stop"] for t in TF])), stop_reasons=C(TR[t]["stop_reason"] for t in TF).most_common(8),
                       branches=dict(tot), generate_attempts=int(sum(tot.values())), with_video=int(sum(TR[t]["n_gen_video"] for t in TF)),
                       dropped_tail_frames=int(sum(TR[t]["tail_i2v"] for t in TF)), last_frame_only_i2v=int(sum(TR[t]["last_only"] for t in TF)),
                       last_frame_with_ref_video=int(sum(TR[t]["tail_with_ref"] for t in TF)), dropped_reference_images=int(sum(TR[t]["dropped_img"] for t in TF)),
                       no_clip=dict(C(CL[t][1] for t in T if not CL[t][0])), finished_tasks=len(TF))
    # nofit tasks, listed apart: Calls = 1 (text baseline, counted for every task) + generate calls completed before the stop
    # (the runner's generator_calls_completed, which excludes the baseline); without that field, the truncated trace; else unknown
    def nf_call(t):
        v = NOFIT[t].get("generator_calls_completed")
        if isinstance(v, int) and not isinstance(v, bool):
            return 1 + v
        return NFT[t]["calls"] if NFT.get(t) else None
    nf_calls = {t: nf_call(t) for t in NF}
    k_all = int(x.sum()) + len(NF)
    out["nofit"] = dict(rule="D-651 add. 33: alone on one GPU for >= 140 min from claim to stop, not finished: terminal, fail, no clip, not rerun", n=len(NF), tasks=NF,
                        rows={t: NOFIT[t] for t in NF}, list=NOFIT_ENV, list_sha256=sha(NOFIT_ENV) if NOFIT_ENV else None, calls=nf_calls,
                        calls_rule="1 (text baseline) + generator_calls_completed; checked against the truncated trace", truncated_attempt_archive=NFA,
                        pass_if_all_nofit_passed=dict(k=k_all, n=N, rate=pct(k_all, N), rate_half_up=half_up(Fraction(100 * k_all, N))),
                        calls_mean_incl_nofit=(float(np.mean(calls + [nf_calls[t] for t in NF])) if NF and all(v is not None for v in nf_calls.values()) else None),
                        calls_total_counted_incl_nofit=(int(sum(calls) + sum(nf_calls.values())) if all(v is not None for v in nf_calls.values()) else None),
                        calls_total_incl_voided_incl_nofit=(int(sum(calls) + sum(nf_calls.values()) + vsum) if all(v is not None for v in nf_calls.values()) else None))
    out["reruns"] = dict(manual_restart=RESTART, lost_archive=LOST, multi_rc_line=MULTI, union=RERUN, voided_dirs=VOID)
    xr = np.array([int(ST[t] == "pass") for t in RT])
    out["sensitivity_excl_reruns"] = dict(tasks=len(RT), **{"pass": rate_block(int(xr.sum()), len(RT), boot(xr)) if RT else None})
    if OURS is not None:
        def paired(L):
            yv = np.array([OURS[t] for t in L])
            xv = np.array([int(ST[t] == "pass") for t in L])
            dv = yv - xv
            lo, hi = boot(dv)
            k = int(dv.sum())
            return dict(n=len(L), ours_k=int(yv.sum()), newton_k=int(xv.sum()), diff=pct(k, len(L)), diff_half_up=half_up(Fraction(100 * k, len(L))),
                        ci95=[100 * lo / len(L), 100 * hi / len(L)], ci95_half_up=[half_up(Fraction(100 * Fraction(lo)) / len(L)), half_up(Fraction(100 * Fraction(hi)) / len(L))],
                        ci_contains_0=bool(lo <= 0 <= hi), direction="Ours - NEWTON")
        out["paired_ours_minus_newton"] = paired(T)
        out["paired_excl_reruns"] = paired(RT) if RT else None
    else:
        out["paired_ours_minus_newton"] = "skipped: Ours source not reproduced" if s != "test100" else "skipped: self-test split"
    fam = {}
    for f in sorted({t[:2] for t in T}):
        L = [t for t in T if t[:2] == f]
        fam[f] = dict(n=len(L), newton_pass=sum(ST[t] == "pass" for t in L), ours_pass=sum(OURS[t] for t in L) if OURS else None, statuses=dict(C(ST[t] for t in L)))
    out["by_family"] = fam
    out["per_task"] = {t: dict(m014=ST[t], clip=bool(CL[t][0]), no_clip_reason=CL[t][1], calls=(nf_calls[t] if t in NF else TR[t]["calls"]),
                               turns=((NFT.get(t) or {}).get("turns") if t in NF else TR[t]["turns"]), rerun=t in RERUN,
                               ours=(OURS[t] if OURS else None)) for t in T}
    out["error_inventory"] = [dict(kind=k[0], src=k[1], text=k[2], count=v, tasks=sorted(inv_t[k])) for k, v in inv.most_common()]
    out["reported_not_blocking"] = soft

    print(f"\n== {s}: Table 4 NEWTON cell (m0.1.4 + g0.1, fixed denominator {N})")
    print(f"pass {fmt(out['pass'])}")
    print(f"statuses {dict(sc)}")
    print(f"Unmeas. (no clip included) {nu}/{N} = {out['unmeas']['rate']!r} % (half-up {out['unmeas']['rate_half_up']}); {'; '.join(f'{k}: {v}' for k, v in sorted(cat.items()))}")
    print(f"  unmeasurable with gate pass: {out['unmeas']['unmeasurable_with_gate_pass']} of {sc['unmeasurable']} (Unmeas. counted regardless of gate, as the other rows)")
    lp = out["loop"]
    print(f"Calls (baseline = 1) mean {lp['calls_mean']:.3f} over {len(TF)}{'' if len(TF) == N else ' finished tasks'}; total counted {lp['calls_total_counted']}; total incl. {lp['voided_attempts']} voided attempts {lp['calls_total_incl_voided']}"
          f"{' (lower bound: ' + str(len(void_no_trace)) + ' voided dirs without trace)' if void_no_trace else ''}; voided generate calls {lp['voided_generate_calls']}")
    print(f"turns mean {lp['turns_mean']:.2f}, stopped early {100 * lp['stopped_early']:.1f} %; Calls dist {lp['calls_dist']}; turn dist {lp['turns_dist']}")
    print(f"stop reasons {lp['stop_reasons']}")
    ng = lp["generate_attempts"]
    print(f"branches {({k: f'{v} ({100 * v / ng:.1f} %)' for k, v in tot.items()}) if ng else {}} generate attempts {ng} with a video {lp['with_video']}")
    print(f"dropped tail frames (i2v) {lp['dropped_tail_frames']}, last frame only i2v {lp['last_frame_only_i2v']}, last frame with ref video {lp['last_frame_with_ref_video']}, dropped reference images {lp['dropped_reference_images']}")
    print(f"no clip {sum(lp['no_clip'].values())}: {lp['no_clip']}")
    if NF:
        nf = out["nofit"]
        print(f"\n== wall-clock rule (D-651 add. 33): {nf['n']} task(s) counted as a fail without a clip: {NF}; Calls (1 baseline + generate calls completed before the stop) {nf_calls}")
        print(f"   pass if all of them had passed: {k_all}/{N} = {nf['pass_if_all_nofit_passed']['rate']!r} % (half-up {nf['pass_if_all_nofit_passed']['rate_half_up']}); "
              f"Table 4 Calls = mean over all {N} tasks, these included: {nf['calls_mean_incl_nofit']}; total counted {nf['calls_total_counted_incl_nofit']}; "
              f"total incl. voided attempts {nf['calls_total_incl_voided_incl_nofit']}")
    print(f"\n== rerun tasks, listed apart: union {len(RERUN)} {[(t, (nf_calls[t] if t in NF else TR[t]['calls']), ST[t] == 'pass') for t in RERUN]}")
    print(f"sensitivity excluding reruns (n={len(RT)}): {fmt(out['sensitivity_excl_reruns']['pass']) if RT else 'no tasks'}; Calls mean {lp['calls_mean_excl_reruns']}")
    if OURS is not None:
        for nm, k in (("paired Ours - NEWTON", "paired_ours_minus_newton"), ("paired Ours - NEWTON excluding reruns", "paired_excl_reruns")):
            r = out[k]
            if r:
                print(f"{nm}: n={r['n']} Ours {r['ours_k']} vs NEWTON {r['newton_k']}; diff {r['diff']!r} (half-up {r['diff_half_up']}); 95 % CI {r['ci95'][0]!r} to {r['ci95'][1]!r} "
                      f"(half-up {r['ci95_half_up'][0]} to {r['ci95_half_up'][1]}); CI {'contains 0' if r['ci_contains_0'] else 'excludes 0'} (unrounded; endpoint exactly 0 = contains 0)")
    else:
        print(f"paired difference: {out['paired_ours_minus_newton']}")
    print("\n== by family")
    for f, v in fam.items():
        print(f, v)
    os.makedirs(OUT_DIR, exist_ok=True)
    o = f"{OUT_DIR}/read108g_{s}.json"
    with open(o + ".tmp", "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=str)
    os.replace(o + ".tmp", o)
    print(f"\nwrote {o}")
    if s == "test100":
        return selftest_compare(out)
    return True


def selftest_compare(out):
    ref = json.load(open(f"{PV}/readouts/readouts/e108/read108.json"))
    bad = []

    def eq(name, a, b):
        ok = a == b if not isinstance(a, float) else abs(a - b) < 1e-12
        sa, sb = str(a), str(b)
        if len(sa) > 300:
            sa, sb = f"{len(a)} entries", f"{len(b)} entries, differing {sorted(k for k in set(a) | set(b) if (a.get(k) if isinstance(a, dict) else None) != (b.get(k) if isinstance(b, dict) else None))[:6] if isinstance(a, dict) else (sorted(set(a) ^ set(b))[:6])}"
        print(f"  {'ok  ' if ok else 'FAIL'} self-test {name}: {sa} vs read108.json {sb}")
        if not ok:
            bad.append(name)

    print("\n== self-test against e108/read108.json")
    eq("pass n", out["pass"]["k"], ref["status_m014"]["pass"])
    eq("statuses", out["status_m014"], ref["status_m014"])
    eq("Unmeas. total", out["unmeas"]["k"], sum(ref["unmeas_m014"].values()))
    eq("Unmeas. by reason", out["unmeas"]["by_reason"], ref["unmeas_m014"])
    eq("Calls mean", out["loop"]["calls_mean"], ref["calls_mean_all"])
    eq("Calls mean excluding reruns", out["loop"]["calls_mean_excl_reruns"], ref["calls_mean_excl_reruns"])
    eq("branches", out["loop"]["branches"], ref["branches"])
    eq("tasks without a clip", sum(not v["clip"] for v in out["per_task"].values()), sum(not v["clip"] for v in ref["per_task"].values()))
    eq("per-task status/clip/no-clip reason", {t: (v["m014"], v["clip"], v["no_clip_reason"]) for t, v in out["per_task"].items()},
       {t: (v["m014"], v["clip"], v["no_clip_reason"]) for t, v in ref["per_task"].items()})
    eq("Unmeas. per task", sorted((r["task"], r["category"]) for r in out["unmeas_per_task"]),
       sorted((r["task"], r["category"]) for r in ref["unmeas_per_task"] if r["ruler"] == "m014"))
    eq("excl. reruns pass n / tasks", (out["sensitivity_excl_reruns"]["pass"]["k"], out["sensitivity_excl_reruns"]["tasks"]),
       (ref["report/excl-reruns/m014"]["b_n"], ref["report/excl-reruns/m014"]["n"]))
    print(f"self-test: {'MATCH' if not bad else 'MISMATCH ' + str(bad)}")
    return not bad


if __name__ == "__main__":
    if SELFTEST:
        names = [x for x in os.environ.get("E108G_SPLITS", "test100").split(",") if x]
    else:
        names = [x for x in os.environ.get("E108G_SPLITS", "unseen300,hard76").split(",") if x]
    known = {"unseen300", "hard76"} | ({"test100"} if SELFTEST else set())
    if not names or set(names) - known:
        sys.exit(f"unknown split(s) {sorted(set(names) - known)}; known {sorted(known)}")
    if not DRY and not SELFTEST:
        done = [s for s in names if os.path.exists(f"{OUT_DIR}/read108g_{s}.json")]
        if done:
            sys.exit(f"refusing: {[f'read108g_{s}.json' for s in done]} exist in {OUT_DIR}; each split is read once (set E108G_SPLITS to the others)")
    if SELFTEST:   # a self-test may use a real split name only on a synthetic layout under E108G_TEST_OUT (never on the real outputs)
        tout = os.path.realpath(TEST_OUT) + os.sep
        for s in names:
            if s == "test100":
                ov = [k for k in ("SYNC", "RUN", "SCORE", "PT") if os.environ.get(f"E108G_{k}_TEST100")
                      and not os.path.realpath(os.environ[f"E108G_{k}_TEST100"]).startswith(tout)]
                if ov:
                    sys.exit(f"refusing: E108G_*_TEST100 overrides must lie under {TEST_OUT}; not there: {ov}")
                continue
            c = cfg_of(s)
            real = [k for k in ("sync", "run", "score", "pt") if not (c[k] and os.path.realpath(c[k]).startswith(tout))]
            if real:
                sys.exit(f"refusing: E108G_SELFTEST with split {s} needs sync, run, score and per_task under {TEST_OUT}; not there: {real}")
    res = {}
    for s in names:
        try:
            res[s] = read_split(cfg_of(s))
        except Abort as e:
            print(f"\n{s}: NOT READ: {e}")
            res[s] = False
        except Exception:  # noqa: BLE001  -- one split's crash must not take the other split's read with it
            import traceback
            traceback.print_exc(file=sys.stdout)
            print(f"\n{s}: NOT READ (exception above); nothing written for it")
            res[s] = False
    print(f"\n== summary: {', '.join(f'{s} ' + ('ready' if DRY and v else 'read' if v else 'NOT READ' if not DRY else 'not ready') for s, v in res.items())}")
    sys.exit(0 if all(res.values()) else 1)
