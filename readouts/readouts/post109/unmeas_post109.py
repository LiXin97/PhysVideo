#!/usr/bin/env python3
"""Post-109b/109c recompute of the unmeasurable-reason breakdowns (descriptive; no new read of any pass rate).
OLD mode reproduces every published number from the old sources and asserts it; only then NEW mode swaps the rerun tasks' rows
(VideoCoCo: EXP-109b, all three splits; PhysAgent: EXP-109c segment A MAIN, subset100) and recomputes with classify.py's ORDER/RULES.
classify.py is never run: its ORDER/LABEL/RULES/cat_of_reason/bad_reasons/classify statements are exec'd from their exact source segments.
Writes (atomic) post109_out.json, post109_out.txt, readvc_post109b.json next to this file. Stops (exit 1, nothing written) on any mismatch.
usage: python3 -I unmeas_post109.py [--physagent-segments A | A,B]      (segment B = PhysAgent on unseen300 + hard76, EXP-109c B MAIN reading; adds readpa_post109c.json)"""
import argparse, ast, collections, glob, hashlib, json, os, re, sys
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
RO = f"{PV}/readouts/readouts"
HERE = f"{RO}/post109"
sys.dont_write_bytecode = True
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--physagent-segments", default="A")
ARGS = ap.parse_args()
SEGS = set(ARGS.physagent_segments.split(","))
if SEGS not in ({"A"}, {"A", "B"}):
    sys.exit(f"--physagent-segments must be A or A,B, got {ARGS.physagent_segments!r}")
SEG_B = "B" in SEGS

jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
C = collections.Counter
FAIL = []


def need(name, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {name}{(' : ' + str(detail)) if detail != '' and not ok else ''}")
    if not ok:
        FAIL.append(name)


def stop_if_failed(stage):
    if FAIL:
        print(f"\nSTOP after {stage}: {len(FAIL)} failed check(s): {FAIL}")
        sys.exit(1)


def aw(path, text):
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


# ---------------------------------------------------------------- classify.py's own definitions, exec'd from their source segments
CL = f"{RO}/unmeas_reasons/classify.py"
csrc = open(CL).read()
ns = {"re": re, "PRIMARY": PRIMARY}
segs = []
for node in ast.parse(csrc).body:
    nm = None
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in ("ORDER", "LABEL", "RULES"):
        nm = node.targets[0].id
    elif isinstance(node, ast.FunctionDef) and node.name in ("cat_of_reason", "bad_reasons", "classify"):
        nm = node.name
    if nm:
        seg = ast.get_source_segment(csrc, node)
        assert seg in csrc
        segs.append((nm, seg))
        exec(seg, ns)
assert [n for n, _ in segs] == ["ORDER", "LABEL", "RULES", "cat_of_reason", "bad_reasons", "classify"], [n for n, _ in segs]
SEG_SHA = hashlib.sha256("\n".join(s for _, s in segs).encode()).hexdigest()[:16]
ORDER, LABEL, classify = ns["ORDER"], ns["LABEL"], ns["classify"]
KEYS = ORDER[:-1]  # the eight rows of the tables ("other" is not a row; classify.py asserts nothing falls there for these rows, checked below)
hu = lambda x, q="0.1": str(Decimal(x).quantize(Decimal(q), ROUND_HALF_UP))


def rows_by_vid(files):
    d, dup, dupdiff = {}, 0, 0
    for f in files:
        for r in jl(f):
            v = r["video_id"]
            if v in d:
                dup += 1
                dupdiff += d[v].get("quantities") != r.get("quantities")
            d[v] = r
    return d, dup, dupdiff


def hidden(t):
    return json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json"))


# ================================================================ 100-task subset: VideoCoCo and PhysAgent
def vc_subset_old_src():
    pt = jl(f"{CK}/EXP-078/v1score/per_task_v1b.jsonl")
    m1, d1, x1 = rows_by_vid(glob.glob(f"{CK}/EXP-078/v1score/scores/meas_*.jsonl"))
    m2, d2, x2 = rows_by_vid(glob.glob(f"{CK}/EXP-078/v1redo_score/scores/meas_*.jsonl"))
    print(f"  VideoCoCo subset old meas: dup video_ids {d1}+{d2}, differing {x1}+{x2}")
    return pt, m1, m2


def vc_subset_classify(rows, lookup):
    """rows: per-task table rows (one per task). classify.py l.58-68 (VideoCoCo block), lookup(row) -> meas record."""
    out = {}
    for r in rows:
        s, t = r["m014_status"], r["task"]
        if s.startswith("draft_fail"):
            out[t] = ("no_clip", [s])
        elif s == "unmeasurable":
            c, rs = classify(lookup(r), r["phenomenon"])
            assert c, t
            out[t] = (c, rs)
    return out


def pa_old_src():
    rows = [r for r in jl(f"{PV}/exp/results/EXP-081b/table/per_task.jsonl") if r["arm"] == "P1-b8"]
    files = sorted(glob.glob(f"{CK}/EXP-081b/run/measure/m014_rs_[0-9]*.jsonl")) + sorted(glob.glob(f"{CK}/EXP-081b/run/measure_incr/m014_rs_*.jsonl"))
    meas, dup, dd = rows_by_vid(files)
    print(f"  PhysAgent subset old meas: dup video_ids {dup}, differing {dd}")
    return rows, meas


def pa_classify(rows, lookup):
    """classify.py l.71-84 (PhysAgent block), verbatim conditions."""
    out = {}
    for r in rows:
        t = r["task"]
        vid = f"{t}::seed{r['seed']}::rs"
        if r["kind"] != "ok" and r["m014_rs"] in ("no_video", "crash", None) or r.get("crash_class"):
            out[t] = ("no_clip", [str(r.get("crash_class") or r["kind"])])
        elif r.get("mask_rejected"):
            out[t] = ("mask_rejected", [str(r.get("m014_rs_as_measured"))])
        elif r["m014_rs"] == "unmeasurable":
            c, rs = classify(lookup(vid), r["phenomenon"])
            assert c, t
            out[t] = (c, rs)
    return out


def tally(cl):
    ct = C(c for c, _ in cl.values())
    cats = {k: sorted(t for t, (c, _) in cl.items() if c == k) for k in KEYS if ct[k]}
    other = ct.get("other", 0)
    return dict(counts={LABEL[k]: ct[k] for k in KEYS}, total=sum(ct.values()), other=other, tasks=cats)


def subset_numbers(vc_rows, vc_cl, pa_rows, pa_cl):
    """every subset quantity the supplement quotes, from the merged per-task rows"""
    out = {}
    for nm, cl in (("VideoCoCo", vc_cl), ("PhysAgent", pa_cl)):
        t = tally(cl)
        ct = t["counts"]
        ev = ct[LABEL["event_absent"]] + ct[LABEL["motion_law_misfit"]]
        den = t["total"] - ct[LABEL["no_clip"]] - ct[LABEL["mask_rejected"]]
        out[nm] = dict(table=t, event_pair=[ev, den])
    # "Before any measurement": VideoCoCo = m0.1.4 unmeasurable over delivered clips; PhysAgent = P1-b8 / m0.1.4 / rs as measured over kind ok
    clips = [r for r in vc_rows if not r["m014_status"].startswith("draft_fail")]
    out["VideoCoCo"]["before_meas"] = [sum(r["m014_status"] == "unmeasurable" for r in clips), len(clips)]
    ok = [r for r in pa_rows if r["kind"] == "ok"]
    out["PhysAgent"]["before_meas"] = [sum(r["m014_rs_as_measured"] == "unmeasurable" for r in ok), len(ok)]
    # independent measurer: VideoCoCo mind_status over non-C3 delivered; PhysAgent P1-b8 / m-ind / rs as measured, non-C3, kind ok
    vs = [r for r in vc_rows if not r["task"].startswith("C3") and not r["m014_status"].startswith("draft_fail")]
    out["VideoCoCo"]["mind"] = [sum(r["mind_status"] == "unmeasurable" for r in vs), len(vs)]
    ps = [r for r in ok if not r["task"].startswith("C3")]
    out["PhysAgent"]["mind"] = [sum(r["mind_rs_as_measured"] == "unmeasurable" for r in ps), len(ps)]
    return out


# ================================================================ Unseen / Hard VideoCoCo
def uh_old_src():
    VC = json.load(open(f"{RO}/e109/readvc.json"))
    IN = {r["task"]: r for r in jl(f"{CK}/EXP-109/physagent/inputs/inputs.jsonl")}
    M = {}
    for lab in ("first", "r2"):
        rr, dup, dd = rows_by_vid(sorted(glob.glob(f"{CK}/EXP-109/score/{lab}/scores/meas_[0-9]*.jsonl")))
        need(f"EXP-109 {lab} meas: no duplicate video_id", dup == 0, dup)
        need(f"EXP-109 {lab} and the other label hold different tasks", not (set(rr) & set(M)))
        M.update(rr)
    return VC, IN, M


def uh_block(split, L, st, M):
    """readvc.py l.235-250 (block), with its Unmeas. categories"""
    x = [st[t] == "pass" for t in L]
    rng = np.random.default_rng(0)
    xa = np.asarray(x, float)
    m = xa[rng.integers(0, len(xa), (10000, len(xa)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    u = C()
    for t in L:
        if st[t].startswith("draft_fail"):
            u["no_clip:" + st[t].split(":", 1)[1]] += 1
        elif st[t] == "unmeasurable":
            c, _ = classify(M[t], hidden(t)["phenomenon"])
            assert c, t
            u[c] += 1
    n_un = sum(u.values())
    n_clip = sum(not st[t].startswith("draft_fail") for t in L)
    return dict(n=len(L), pass_n=int(sum(x)), rate=100 * xa.mean(), lo=100 * lo, hi=100 * hi, unmeas_n=n_un, unmeas=100 * n_un / len(L),
                unmeas_cat=dict(u), calls_mean=n_clip / len(L), status=dict(C(st[t] for t in L)))


def vc_status_recompute(t, meas, gate):
    """readvc.py l.172-185 for a clip row (copy; used only to cross-check the rerun per-task rows)"""
    h = hidden(t)
    q = (meas or {}).get("quantities") or {}
    if meas is None:
        return "no_row"
    if not all((q.get(n) or {}).get("status") == "ok" for n in PRIMARY[h["phenomenon"]]):
        return "unmeasurable"
    if not (gate or {}).get("pass"):
        return "gate_fail"
    return "pass" if all(within(n, q[n]["value"], h["key_quantities"][n]) for n in PRIMARY[h["phenomenon"]]) else "measure_fail"


def vc_rerun_load(split):
    pt = {r["task"]: r for r in jl(f"{PV}/exp/results/EXP-109b/per_task_{split}.jsonl")}
    d = f"{CK}/EXP-109b/score/{split}/scores"
    M, dm, _ = rows_by_vid(sorted(glob.glob(f"{d}/meas_[0-9]*.jsonl")))
    G, dg, _ = rows_by_vid(sorted(glob.glob(f"{d}/gate_[0-9]*.jsonl")))
    need(f"109b {split}: one meas / gate row per video_id", dm == 0 and dg == 0, (dm, dg))
    clips = {t for t, r in pt.items() if r["delivered"] is True}
    need(f"109b {split}: meas and gate rows = the delivered rerun tasks", set(M) == clips and set(G) == clips, (len(M), len(G), len(clips)))
    for t, r in pt.items():
        st = r["m014_status"] if r["delivered"] is True else "draft_fail:" + str(r["v1_fail_reason"])
        if r["delivered"] is True:
            need(f"109b {split} {t}: per-task status = recomputed from rows", vc_status_recompute(t, M.get(t), G.get(t)) == st, (st,))
    return pt, M


# ================================================================ segment B: PhysAgent on Unseen / Hard (readpa.py's definitions)
E109PA = f"{CK}/EXP-109/physagent"
PA_UH_KEYS = ("n", "pass_n", "rate", "lo", "hi", "unmeas_n", "unmeas", "unmeas_cat", "calls_mean", "calls_mean_with_clip", "status")


def pa_uh_status(r):
    """readpa.py status() for a per-task table row: no clip -> crash_noclip, mask-rejected clip -> mask_reject_clip, else the rs reading.
    (infra_giveup -> infra_missing in readpa; need() below makes sure no counted row has it)"""
    if r["kind"] != "ok":
        return "crash_noclip" if r["kind"] == "flow_crash" else "infra_missing"
    return "mask_reject_clip" if r["mask_rejected"] else r["m014_rs"]


def pa_uh_cat(r, st, rec):
    """readpa.py unmeas(): no clip -> 'no_clip:<kind>', mask-rejected -> 'mask_rejected', unmeasurable -> first category of the non-ok primary quantities"""
    if st == "pass":
        return None
    if r["kind"] != "ok":
        return "no_clip:" + str(r["kind"])
    if r["mask_rejected"]:
        return "mask_rejected"
    if st == "unmeasurable":
        c, _ = classify(rec, hidden(r["task"])["phenomenon"])
        assert c, r["task"]
        return c
    return None


def pa_uh_block(L, rows, ST, CAT):
    """readpa.py block(): bootstrap of the pass rate (default_rng(0), 10000), Unmeas. count / categories, calls over clips"""
    xa = np.asarray([ST[t] == "pass" for t in L], float)
    m = xa[np.random.default_rng(0).integers(0, len(xa), (10000, len(xa)))].mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    u = C(CAT[t] for t in L)
    n_un = sum(v for k, v in u.items() if k)
    calls = [rows[t]["gen_calls"] for t in L]
    cc = [x for x in calls if x]
    return dict(n=len(L), pass_n=int(xa.sum()), rate=100 * xa.mean(), lo=100 * lo, hi=100 * hi, unmeas_n=n_un, unmeas=100 * n_un / len(L),
                unmeas_cat={k: v for k, v in u.items() if k}, calls_mean=float(np.mean(calls)), calls_mean_with_clip=float(np.mean(cc)),
                status=dict(C(ST[t] for t in L)))


def pa_uh_old():
    """EXP-109 PhysAgent P1-b8 rows (the table_run* per_task files, one row per task, owner root = the table's root), the owner root's rs measure rows"""
    IN = {r["task"]: r for r in jl(f"{E109PA}/inputs/inputs.jsonl")}
    rows, root = {}, {}
    for f in sorted(glob.glob(f"{E109PA}/table_run*/per_task.jsonl")):
        rt = f.split("/")[-2][len("table_"):]
        for r in jl(f):
            if r["arm"] == "P1-b8":
                need(f"EXP-109 PA {r['task']}: one P1-b8 row", r["task"] not in rows)
                rows[r["task"]], root[r["task"]] = r, rt
    need("EXP-109 PA: P1-b8 rows = the 376 inputs", set(rows) == set(IN) and len(IN) == 376, (len(rows), len(IN)))
    M, dd_all = {}, 0
    for rt in sorted(set(root.values())):
        files = sorted(glob.glob(f"{E109PA}/{rt}/measure/m014_rs_[0-9]*.jsonl")) + sorted(glob.glob(f"{E109PA}/{rt}/measure_incr/m014_rs_incr.jsonl"))
        m, dup, dd = rows_by_vid(files)
        dd_all += dd
        for v, r in m.items():
            M[(rt, v)] = r
    need("EXP-109 PA: repeated measure rows within a root carry identical quantities", dd_all == 0, dd_all)
    return IN, rows, root, M


def pa_uh_old_blocks(IN, rows, root, M):
    ST = {t: pa_uh_status(r) for t, r in rows.items()}
    need("EXP-109 PA: no infra_missing / unexpected status", not [t for t, s in ST.items() if s not in ("pass", "unmeasurable", "gate_fail", "measure_fail", "crash_noclip", "mask_reject_clip")])
    CAT = {}
    for t, r in rows.items():
        vid = f"{t}::seed{r['seed']}::rs"
        if r["kind"] == "ok":
            need(f"EXP-109 PA {t}: has its pick's rs measure row in the owner root", (root[t], vid) in M)
        CAT[t] = pa_uh_cat(r, ST[t], M.get((root[t], vid)))
    SPL = {s: [t for t, r in IN.items() if r["split"] == s] for s in ("unseen300", "hard76")}
    B = {}
    for s, L in SPL.items():
        B[s] = pa_uh_block(L, rows, ST, CAT)
        B[s + "/no-t2v-k0-fallback"] = pa_uh_block([t for t in L if IN[t]["input_source"] != "t2v_k0"], rows, ST, CAT)
    return SPL, ST, CAT, B


def pa_uh_compare(tag, got, want):
    """readpa.json block vs recomputed block: counts exact, floats to 1e-9"""
    for k in ("n", "pass_n", "unmeas_n", "unmeas_cat", "status"):
        need(f"{tag} {k}", got[k] == want[k], (got[k], want[k]))
    for k in ("rate", "lo", "hi", "unmeas", "calls_mean", "calls_mean_with_clip"):
        need(f"{tag} {k}", abs(got[k] - want[k]) < 1e-9, (got[k], want[k]))


UH_ROWS = [("no_clip:",), ("mask_rejected",), ("object_not_found",), ("camera_moves",), ("object_lost",), ("event_absent",), ("event_too_short",), ("motion_law_misfit",)]  # make_unmeas_uh.py ROWS order


def uh_row_counts(cat):
    """make_unmeas_uh.py column(): the eight rows; every category must map to one"""
    cat = dict(cat)
    out = []
    for keys in UH_ROWS:
        ks = [k for k in cat if any(k == p or (p.endswith(":") and k.startswith(p)) for p in keys)]
        out.append(sum(cat.pop(k) for k in ks))
    need("segment B: every unmeasurable category maps to a row of make_unmeas_uh.py", not cat, cat)
    return out


def pa_uh_new(IN, rows, root, M, SPLo):
    """EXP-109c B MAIN rows replace the old rows of the rerun tasks (read109c rerun_tasks minus the ruled-old ones); returns merged rows / status / categories / blocks"""
    c109 = {s: json.load(open(f"{RO}/e109c/read109c_{s}.json")) for s in ("unseen300", "hard76")}
    pm = {s: c109[s]["per_task_merged"] for s in c109}
    binp = c109["unseen300"]["inputs"]["B"]
    need("109c B: both splits read the same per-task table and run", c109["hard76"]["inputs"]["B"]["SCORE"] == binp["SCORE"] and c109["hard76"]["tables"]["MAIN"] == c109["unseen300"]["tables"]["MAIN"])
    ptp = c109["unseen300"]["tables"]["MAIN"]["path"]
    newrows = {r["task"]: r for r in jl(ptp) if r["arm"] == "P1-b8"}
    nIN = {r["task"]: r for r in jl(f"{binp['INPUTS']}/inputs.jsonl")}
    sc = binp["SCORE"]
    files = sorted(glob.glob(f"{sc}/measure/m014_rs_[0-9]*.jsonl")) + sorted(glob.glob(f"{sc}/measure_incr/m014_rs_incr.jsonl"))
    nM, dup, dd = rows_by_vid(files)
    print(f"  PhysAgent 109c B meas: {len(files)} files, {len(nM)} video ids, dup {dup}, differing quantities {dd}")
    need("109c B: duplicate meas rows (re-measured shards / measure_incr) carry identical quantities", dd == 0, dd)
    ruled_old = {k.split(" ", 1)[1] for s in c109 for k, v in c109[s]["rulings"].items() if k.startswith("B ") and v["verdict"] == "old"}
    need("109c B: the only ruled-old task is P1-test3-0000", ruled_old == {"P1-test3-0000"}, ruled_old)
    rer = {s: sorted(set(c109[s]["rerun_tasks"]) - ruled_old) for s in c109}
    mrer = {s: sorted(t for t, v in pm[s].items() if v["source"] == "rerun") for s in c109}
    for s in c109:
        need(f"109c B {s}: rerun set = rerun_tasks minus ruled-old = per_task_merged source 'rerun'", rer[s] == mrer[s], (len(rer[s]), len(mrer[s])))
        need(f"109c B {s}: merged tasks = the split's tasks", set(pm[s]) == set(SPLo[s]), (len(pm[s]), len(SPLo[s])))
        need(f"109c B {s}: rerun tasks all in the split's old tasks", set(rer[s]) <= set(SPLo[s]))
    allr = set(rer["unseen300"]) | set(rer["hard76"])
    need("109c B: a B P1-b8 row for every rerun task and for the ruled-old one, nothing else", set(newrows) == allr | ruled_old, (len(newrows), len(allr)))
    mrows, mroot, mIN, mM = {}, {}, {}, {}
    for t, r in rows.items():
        if t in allr:
            mrows[t], mroot[t], mIN[t] = newrows[t], "EXP-109c/B_uh", nIN[t]
            vid = f"{t}::seed{newrows[t]['seed']}::rs"
            if newrows[t]["kind"] == "ok":
                need(f"109c B {t}: has a B meas row for its pick", vid in nM)
                mM[(mroot[t], vid)] = nM[vid]
        else:
            mrows[t], mroot[t], mIN[t] = r, root[t], IN[t]
    for (rt, v), r in M.items():
        if rt != "EXP-109c/B_uh":
            mM[(rt, v)] = r
    for t in allr:
        need(f"109c B {t}: split and phenomenon of the B row = old", nIN[t]["split"] == IN[t]["split"] and newrows[t]["phenomenon"] == rows[t]["phenomenon"])
    ST = {t: pa_uh_status(r) for t, r in mrows.items()}
    need("109c B: no infra_missing / unexpected status in the merged rows", not [t for t, s in ST.items() if s not in ("pass", "unmeasurable", "gate_fail", "measure_fail", "crash_noclip", "mask_reject_clip")])
    CAT = {t: pa_uh_cat(r, ST[t], mM.get((mroot[t], f"{t}::seed{r['seed']}::rs"))) for t, r in mrows.items()}
    SPL = {s: [t for t in SPLo[s]] for s in SPLo}
    B = {}
    for s, L in SPL.items():
        B[s] = pa_uh_block(L, mrows, ST, CAT)
        B[s + "/no-t2v-k0-fallback"] = pa_uh_block([t for t in L if mIN[t]["input_source"] != "t2v_k0"], mrows, ST, CAT)
    # cross-checks against read109c
    for s in c109:
        mm = [t for t in SPL[s] if ST[t] != pm[s][t]["main"]]
        need(f"PhysAgent {s}: every merged status = read109c per_task_merged main", not mm, mm[:5])
        rm = c109[s]["rows"]["main"]
        b = B[s]
        need(f"PhysAgent {s}: merged status counts = read109c rows.main.status", dict(sorted(b["status"].items())) == rm["status"], (dict(sorted(b["status"].items())), rm["status"]))
        need(f"PhysAgent {s}: unmeas_n = read109c rows.main.unmeas_n", b["unmeas_n"] == rm["unmeas_n"], (b["unmeas_n"], rm["unmeas_n"]))
        need(f"PhysAgent {s}: pass_n = read109c rows.main.pass_n", b["pass_n"] == rm["pass_n"], (b["pass_n"], rm["pass_n"]))
        need(f"PhysAgent {s}: calls_mean (2 decimals) = read109c rows.main.calls_mean and cells.calls", round(b["calls_mean"], 2) == rm["calls_mean"] and "%.2f" % b["calls_mean"] == rm["cells"]["calls"], (b["calls_mean"], rm["calls_mean"], rm["cells"]["calls"]))
        need(f"PhysAgent {s}: calls_mean_with_clip = read109c rows.main.calls_mean_with_clip", round(b["calls_mean_with_clip"], 2) == rm["calls_mean_with_clip"], (b["calls_mean_with_clip"], rm["calls_mean_with_clip"]))
        need(f"PhysAgent {s}: Unmeas. % (1 decimal) = read109c cells.unmeas", hu(Decimal(b["unmeas_n"]) * 100 / b["n"]) == rm["cells"]["unmeas"], (hu(Decimal(b["unmeas_n"]) * 100 / b["n"]), rm["cells"]["unmeas"]))
        need(f"PhysAgent {s}: no clip falls in 'other'", "other" not in b["unmeas_cat"])
        need(f"PhysAgent {s}: every unmeasurable rerun task has its B row (checked above) and a category", all(CAT[t] for t in rer[s] if ST[t] == "unmeasurable"))
        uh_row_counts(b["unmeas_cat"])
    return dict(rows=mrows, root=mroot, IN=mIN, ST=ST, CAT=CAT, SPL=SPL, B=B, rerun=rer, ruled_old=sorted(ruled_old), ptp=ptp)


# ================================================================ the whole recompute for one mode
def build(mode):
    R = {}
    # ---- subset: VideoCoCo
    pt, m1, m2 = vc_subset_old_src()
    pt = sorted(pt, key=lambda r: r["task"])
    VR = {}
    if mode == "new":
        sub_pt, sub_M = vc_rerun_load("subset100")
        old_nc = {r["task"] for r in pt if r["m014_status"].startswith("draft_fail")}
        need("109b subset100: the rerun tasks are exactly the old no-clip tasks", set(sub_pt) == old_nc, len(set(sub_pt) ^ old_nc))
        vc_rows = [sub_pt[r["task"]] if r["task"] in sub_pt else r for r in pt]
        lookup = lambda r: sub_M[r["task"]] if r["task"] in sub_pt else (m2 if r.get("redo16") else m1)[r["task"]]
        # the 109b rerun rows carry the columns used below
        for r in vc_rows:
            for c in ("task", "phenomenon", "m014_status", "mind_status", "delivered"):
                assert c in r, (r["task"], c)
        VR = dict(rows=vc_rows, rerun=sorted(sub_pt))
    else:
        vc_rows = pt
        lookup = lambda r: (m2 if r.get("redo16") else m1)[r["task"]]
    vc_cl = vc_subset_classify(vc_rows, lookup)
    # ---- subset: PhysAgent
    pa_rows, pa_meas = pa_old_src()
    pa_rows = sorted(pa_rows, key=lambda r: r["task"])
    plook = lambda vid: pa_meas[vid]
    PRR = []
    if mode == "new":
        allr = jl(f"{PV}/exp/results/EXP-109c/table_A_subset100/per_task.jsonl")
        new_b8 = {r["task"]: r for r in allr if r["arm"] == "P1-b8"}
        old_crash = {r["task"] for r in pa_rows if r["kind"] != "ok"}
        need("109c A: the rerun tasks are exactly the old no-clip tasks", set(new_b8) == old_crash and len(new_b8) == 20, len(set(new_b8) ^ old_crash))
        files = sorted(glob.glob(f"{CK}/EXP-109c/A_subset100/run/measure/m014_rs_[0-9]*.jsonl")) + sorted(glob.glob(f"{CK}/EXP-109c/A_subset100/run/measure_incr/m014_rs_incr.jsonl"))
        nm, dup, dd = rows_by_vid(files)
        print(f"  PhysAgent 109c A meas: {len(files)} files, {len(nm)} video ids, dup {dup}, differing quantities {dd}")
        need("109c A: duplicate meas rows (re-measured shards / measure_incr) carry identical quantities", dd == 0, dd)
        pa_rows = [new_b8[r["task"]] if r["task"] in new_b8 else r for r in pa_rows]
        PRR = sorted(new_b8)
        plook = lambda vid: (nm[vid] if vid in nm else pa_meas[vid])
        for t in new_b8:  # a 109c rerun row must have its own meas row when it is a clip, and none of the old rows may be used for it
            r = new_b8[t]
            if r["kind"] == "ok":
                need(f"109c A {t}: has a 109c meas row", f"{t}::seed{r['seed']}::rs" in nm)
    pa_cl = pa_classify(pa_rows, plook)
    R["subset"] = subset_numbers(vc_rows, vc_cl, pa_rows, pa_cl)
    R["subset"]["_rows"] = dict(vc=vc_rows, pa=pa_rows, vc_cl=vc_cl, pa_cl=pa_cl, vc_rerun=VR.get("rerun", []), pa_rerun=PRR)
    # ---- Unseen / Hard VideoCoCo
    VC, IN, M = uh_old_src()
    R["uh"] = {}
    for s in ("unseen300", "hard76"):
        L = sorted(t for t in VC["per_task"] if IN[t]["split"] == s)
        st = {t: VC["per_task"][t]["status"] for t in L}
        src = {t: VC["per_task"][t]["source"] for t in L}
        Mx = dict(M)
        rer = []
        if mode == "new":
            pt_s, M_s = vc_rerun_load(s)
            need(f"109b {s}: rerun tasks are old no-clip tasks of this split", all(t in st and st[t].startswith("draft_fail") for t in pt_s), sorted(t for t in pt_s if not (t in st and st[t].startswith("draft_fail")))[:4])
            for t, r in pt_s.items():
                st[t] = r["m014_status"] if r["delivered"] is True else "draft_fail:" + str(r["v1_fail_reason"])
                src[t] = "109b"
                if r["delivered"] is True:
                    Mx[t] = M_s[t]
            rer = sorted(pt_s)
        blk = uh_block(s, L, st, Mx)
        R["uh"][s] = dict(block=blk, per_task={t: dict(status=st[t], source=src[t]) for t in L}, rerun=rer)
    return R


# ================================================================ run OLD, assert against the published values
print("== OLD mode: reproduce the published numbers from the old sources")
OLD = build("old")
S = OLD["subset"]
# published, parsed from tables_out.md sec A (VideoCoCo, PhysAgent columns) and the supplement's sentences
pub = {}
sec = None
for l in open(f"{RO}/unmeas_reasons/tables_out.md"):
    if l.startswith("###"):
        sec = l[4:5]
    elif sec == "A" and l.startswith("| ") and not l.startswith("| Reason") and not l.startswith("|---"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        pub[c[0]] = (int(c[1]), int(c[2]))
for nm, ix in (("VideoCoCo", 0), ("PhysAgent", 1)):
    t = S[nm]["table"]
    for k in KEYS:
        need(f"tables_out sec A {nm} / {LABEL[k]}", t["counts"][LABEL[k]] == pub[LABEL[k]][ix], (t["counts"][LABEL[k]], pub[LABEL[k]][ix]))
    need(f"tables_out sec A {nm} total", t["total"] == pub["total"][ix], (t["total"], pub["total"][ix]))
    need(f"{nm}: no clip falls in 'other'", t["other"] == 0, t["other"])
PUB = dict(VideoCoCo=dict(event_pair=[53, 69], before_meas=[69, 88], mind=[48, 68], total=81), PhysAgent=dict(event_pair=[52, 66], before_meas=[76, 80], mind=[45, 64], total=96))
for nm in PUB:
    for k in ("event_pair", "before_meas", "mind"):
        need(f"supplement {nm} {k} {PUB[nm][k]}", S[nm][k] == PUB[nm][k], S[nm][k])
    need(f"Tab. 4 Unmeas. total {nm} = {PUB[nm]['total']}", S[nm]["table"]["total"] == PUB[nm]["total"], S[nm]["table"]["total"])
VCj = json.load(open(f"{RO}/e109/readvc.json"))
for s in ("unseen300", "hard76"):
    b, o = OLD["uh"][s]["block"], VCj[s]
    need(f"readvc.json {s} unmeas_cat", b["unmeas_cat"] == o["unmeas_cat"], (b["unmeas_cat"], o["unmeas_cat"]))
    for k in ("n", "pass_n", "unmeas_n", "status"):
        need(f"readvc.json {s} {k}", b[k] == o[k], (b[k], o[k]))
    for k in ("rate", "lo", "hi", "unmeas", "calls_mean"):
        need(f"readvc.json {s} {k}", abs(b[k] - o[k]) < 1e-9, (b[k], o[k]))
need("make_unmeas_uh.py: Unseen / Hard VideoCoCo totals 237 / 54", (OLD["uh"]["unseen300"]["block"]["unmeas_n"], OLD["uh"]["hard76"]["block"]["unmeas_n"]) == (237, 54))
stop_if_failed("OLD reproduction")
print("  OLD reproduction passed\n")
if SEG_B:
    print("== OLD mode, segment B: PhysAgent Unseen / Hard from the EXP-109 sources must reproduce e109/readpa.json")
    PA_IN, PA_ROWS, PA_ROOT, PA_M = pa_uh_old()
    PA_SPL, PA_ST, PA_CAT, PA_OLD = pa_uh_old_blocks(PA_IN, PA_ROWS, PA_ROOT, PA_M)
    PAj = json.load(open(f"{RO}/e109/readpa.json"))
    for k, b in PA_OLD.items():
        pa_uh_compare(f"readpa.json {k}", b, PAj[k])
    for s_, want in (("unseen300", [82, 24, 3, 0, 12, 88, 17, 61]), ("hard76", [5, 3, 0, 0, 3, 23, 6, 34])):
        need(f"readpa.json {s_}: eight rows of make_unmeas_uh.py = {want}", uh_row_counts(PA_OLD[s_]["unmeas_cat"]) == want, uh_row_counts(PA_OLD[s_]["unmeas_cat"]))
    badp = [t for t, v in PAj["per_task"].items() if (v["status"], v["root"], v["clips"], v["kind"], v["input_source"]) != (PA_ST[t], PA_ROOT[t], PA_ROWS[t]["gen_calls"], PA_ROWS[t]["kind"], PA_IN[t]["input_source"])]
    need("readpa.json per_task: status, root, clips, kind, input_source of all 376 tasks reproduced", not badp and set(PAj["per_task"]) == set(PA_ST), badp[:5])
    need("readpa.json keys = the four blocks + per_task", set(PAj) == set(PA_OLD) | {"per_task"}, sorted(PAj))
    stop_if_failed("OLD reproduction, segment B")
    print("  OLD reproduction, segment B, passed\n")

# ================================================================ NEW mode + cross-checks against the two readouts
print("== NEW mode: rerun rows replace the old rows")
NEW = build("new")
N = NEW["subset"]
b109 = {s: json.load(open(f"{RO}/e109b/read109b_{s}.json")) for s in ("subset100", "unseen300", "hard76")}
c109 = json.load(open(f"{RO}/e109c/read109c_subset100.json"))
rows = N["_rows"]
pm = b109["subset100"]["per_task_merged"]
need("VideoCoCo subset: merged tasks = read109b per_task_merged tasks", {r["task"] for r in rows["vc"]} == set(pm))
mm = [r["task"] for r in rows["vc"] if (r["delivered"], r["m014_status"], r["mind_status"]) != (pm[r["task"]]["delivered"], pm[r["task"]]["m014_status"], pm[r["task"]]["mind_status"])]
need("VideoCoCo subset: every merged status (m0.1.4, m-ind, delivered) = read109b per_task_merged", not mm, mm[:5])
need("VideoCoCo subset: rerun set = read109b rerun set", set(rows["vc_rerun"]) == {t for t, v in pm.items() if v["source"] == "rerun"})
need("VideoCoCo subset: merged status counts = read109b merged.status", dict(C(r["m014_status"] for r in rows["vc"])) == b109["subset100"]["merged"]["status"])
for s in ("unseen300", "hard76"):
    pmu = b109[s]["per_task_merged"]
    got = {t: v["status"] for t, v in NEW["uh"][s]["per_task"].items()}
    mmu = [t for t in pmu if got.get(t) != pmu[t]["status"]]
    need(f"VideoCoCo {s}: every merged status = read109b per_task_merged", set(got) == set(pmu) and not mmu, mmu[:5])
    need(f"VideoCoCo {s}: rerun set = read109b rerun set", set(NEW["uh"][s]["rerun"]) == {t for t, v in pmu.items() if v["source"] == "rerun"})
    need(f"VideoCoCo {s}: merged status counts = read109b merged.status", NEW["uh"][s]["block"]["status"] == b109[s]["merged"]["status"])
    need(f"VideoCoCo {s}: pass_n = read109b merged.pass_n", NEW["uh"][s]["block"]["pass_n"] == b109[s]["merged"]["pass_n"])
cm = c109["per_task_merged"]
der = {}
for r in rows["pa"]:
    t = r["task"]
    c = rows["pa_cl"].get(t, (None,))[0]
    der[t] = "crash_noclip" if c == "no_clip" else "mask_reject_clip" if c == "mask_rejected" else r["m014_rs"]
mm = [t for t in cm if der.get(t) != cm[t]["main"]]
need("PhysAgent subset: merged tasks = read109c per_task_merged tasks", set(der) == set(cm))
need("PhysAgent subset: every merged status (MAIN) = read109c per_task_merged", not mm, mm[:5])
need("PhysAgent subset: rerun set = read109c rerun set", set(rows["pa_rerun"]) == {t for t, v in cm.items() if v["source"] == "rerun"})
need("PhysAgent subset: merged status counts = read109c rows.main.status", dict(sorted(C(der.values()).items())) == c109["rows"]["main"]["status"], (dict(sorted(C(der.values()).items())), c109["rows"]["main"]["status"]))
need("PhysAgent subset: Tab. 4 Unmeas. = unmeas_n of read109c rows.main", N["PhysAgent"]["table"]["total"] == c109["rows"]["main"]["unmeas_n"], (N["PhysAgent"]["table"]["total"], c109["rows"]["main"]["unmeas_n"]))
need("VideoCoCo subset: Tab. 4 Unmeas. = unmeas_n of read109b merged", N["VideoCoCo"]["table"]["total"] == b109["subset100"]["merged"]["unmeas_n"], (N["VideoCoCo"]["table"]["total"], b109["subset100"]["merged"]["unmeas_n"]))
for s in ("unseen300", "hard76"):
    need(f"VideoCoCo {s}: Unmeas. = read109b merged.unmeas_n", NEW["uh"][s]["block"]["unmeas_n"] == b109[s]["merged"]["unmeas_n"], (NEW["uh"][s]["block"]["unmeas_n"], b109[s]["merged"]["unmeas_n"]))
for nm in ("VideoCoCo", "PhysAgent"):
    need(f"{nm} subset: no clip falls in 'other'", N[nm]["table"]["other"] == 0)
stop_if_failed("NEW mode / cross-checks")
if SEG_B:
    print("\n== NEW mode, segment B: EXP-109c B MAIN rows replace the rerun tasks' rows")
    PA_NEW = pa_uh_new(PA_IN, PA_ROWS, PA_ROOT, PA_M, PA_SPL)
    stop_if_failed("NEW mode, segment B")

# ================================================================ outputs
KEEP = ("table", "event_pair", "before_meas", "mind")
out = dict(note="post-109b/109c recompute; descriptive breakdowns only", classify_segments_sha16=SEG_SHA, physagent_segments=ARGS.physagent_segments,
           published=PUB, subset={}, uh={})
for nm in ("VideoCoCo", "PhysAgent"):
    out["subset"][nm] = dict(old={k: S[nm][k] for k in KEEP}, new={k: N[nm][k] for k in KEEP},
                             rerun_tasks=N["_rows"]["vc_rerun" if nm == "VideoCoCo" else "pa_rerun"],
                             per_task_category=dict(old={t: c for t, (c, _) in S["_rows"]["vc_cl" if nm == "VideoCoCo" else "pa_cl"].items()},
                                                    new={t: c for t, (c, _) in N["_rows"]["vc_cl" if nm == "VideoCoCo" else "pa_cl"].items()}))
for s in ("unseen300", "hard76"):
    o, n = OLD["uh"][s], NEW["uh"][s]
    out["uh"][s] = dict(old={k: o["block"][k] for k in ("n", "unmeas_n", "unmeas", "unmeas_cat")}, new={k: n["block"][k] for k in ("n", "unmeas_n", "unmeas", "unmeas_cat")},
                        rerun_tasks=n["rerun"], per_task_category_new={t: v["status"] for t, v in n["per_task"].items() if v["status"] == "unmeasurable" or v["status"].startswith("draft_fail")},
                        changed_tasks={t: [o["per_task"][t]["status"], n["per_task"][t]["status"]] for t in n["rerun"]})
if SEG_B:
    pu = {}
    for k in PA_OLD:
        o, n = PA_OLD[k], PA_NEW["B"][k]
        pu[k] = dict(old={x: o[x] for x in ("n", "unmeas_n", "unmeas", "unmeas_cat")}, new={x: n[x] for x in ("n", "unmeas_n", "unmeas", "unmeas_cat")},
                     old_rows=uh_row_counts(o["unmeas_cat"]), new_rows=uh_row_counts(n["unmeas_cat"]))
    for s_ in ("unseen300", "hard76"):
        r_ = PA_NEW["rerun"][s_]
        pu[s_]["rerun_tasks"] = r_
        pu[s_]["changed_tasks"] = {t: [PA_ST[t], PA_NEW["ST"][t]] for t in r_}
        pu[s_]["per_task_category_new"] = {t: PA_NEW["CAT"][t] for t in PA_NEW["SPL"][s_] if PA_NEW["CAT"][t]}
        old_m = {t for t in PA_SPL[s_] if PA_IN[t]["input_source"] != "t2v_k0"}
        new_m = {t for t in PA_NEW["SPL"][s_] if PA_NEW["IN"][t]["input_source"] != "t2v_k0"}
        pu[s_ + "/no-t2v-k0-fallback"]["membership_changed_vs_old"] = sorted(old_m ^ new_m)
    out["physagent_uh"] = pu
aw(f"{HERE}/post109_out.json", json.dumps(out, indent=1, ensure_ascii=False))
if SEG_B:
    pr = {k: PA_NEW["B"][k] for k in PA_OLD}
    pr["per_task"] = {t: dict(status=PA_NEW["ST"][t], root=PA_NEW["root"][t], clips=PA_NEW["rows"][t]["gen_calls"], kind=PA_NEW["rows"][t]["kind"], input_source=PA_NEW["IN"][t]["input_source"],
                              source="109c" if t in PA_NEW["rerun"]["unseen300"] + PA_NEW["rerun"]["hard76"] else "109") for t in PA_IN}
    pr["_note"] = "post-109c B merge; same keys/shape as e109/readpa.json plus per_task.source (109c for the rerun tasks, root EXP-109c/B_uh); the ruled-old P1-test3-0000 keeps its EXP-109 row; no-t2v-k0-fallback = input_source != t2v_k0 of the inputs of the counted run"
    aw(f"{HERE}/readpa_post109c.json", json.dumps(pr, indent=1, ensure_ascii=False))
rv = {}
for s in ("unseen300", "hard76"):
    rv[s] = NEW["uh"][s]["block"]
rv["per_task"] = {t: v for s in ("unseen300", "hard76") for t, v in NEW["uh"][s]["per_task"].items()}
rv["_note"] = "post-109b merge; same keys/shape as readvc.json (no first-pass-as-is sensitivity keys); per_task = {status, source} with source 109b for rerun tasks"
aw(f"{HERE}/readvc_post109b.json", json.dumps(rv, indent=1, ensure_ascii=False))

L = ["post-109 unmeasurable breakdown (old -> new)", f"classify.py segments sha16 {SEG_SHA}; PhysAgent segments {ARGS.physagent_segments}" + ("" if SEG_B else " (segment B pending)"), ""]
for nm in ("VideoCoCo", "PhysAgent"):
    L.append(f"{nm}, 100-task subset (counts of tasks)")
    for k in KEYS:
        L.append(f"  {LABEL[k]}: {S[nm]['table']['counts'][LABEL[k]]} -> {N[nm]['table']['counts'][LABEL[k]]}")
    L.append(f"  total: {S[nm]['table']['total']} -> {N[nm]['table']['total']}")
    for k, d in (("event_pair", "event_absent + motion_law_misfit / (total - no_clip - mask_rejected)"), ("before_meas", "before any measurement"), ("mind", "independent measurer unmeasurable / videos")):
        L.append(f"  {d}: {S[nm][k][0]} of {S[nm][k][1]} -> {N[nm][k][0]} of {N[nm][k][1]}")
    L.append("")
for s in ("unseen300", "hard76"):
    o, n = OLD["uh"][s]["block"], NEW["uh"][s]["block"]
    L.append(f"VideoCoCo {s}: unmeasurable {o['unmeas_n']} -> {n['unmeas_n']} of {n['n']} ({hu(Decimal(o['unmeas_n']) * 100 / o['n'])}% -> {hu(Decimal(n['unmeas_n']) * 100 / n['n'])}%)")
    L.append(f"  old {dict(sorted(o['unmeas_cat'].items()))}")
    L.append(f"  new {dict(sorted(n['unmeas_cat'].items()))}")
if SEG_B:
    L.append("")
    for k in PA_OLD:
        o, n = PA_OLD[k], PA_NEW["B"][k]
        L.append(f"PhysAgent {k}: unmeasurable {o['unmeas_n']} -> {n['unmeas_n']} of {o['n']} -> {n['n']} ({hu(Decimal(o['unmeas_n']) * 100 / o['n'])}% -> {hu(Decimal(n['unmeas_n']) * 100 / n['n'])}%)")
        L.append(f"  rows (make_unmeas_uh.py order) {uh_row_counts(o['unmeas_cat'])} -> {uh_row_counts(n['unmeas_cat'])}")
        L.append(f"  old {dict(sorted(o['unmeas_cat'].items()))}")
        L.append(f"  new {dict(sorted(n['unmeas_cat'].items()))}")
        L.append(f"  pass {o['pass_n']} -> {n['pass_n']}; Calls mean {o['calls_mean']:.2f} -> {n['calls_mean']:.2f} (with a clip {o['calls_mean_with_clip']:.2f} -> {n['calls_mean_with_clip']:.2f}); status {dict(sorted(n['status'].items()))}")
aw(f"{HERE}/post109_out.txt", "\n".join(L) + "\n")
print("\n" + "\n".join(L))
print(f"\nwrote {HERE}/post109_out.json, post109_out.txt, readvc_post109b.json" + (", readpa_post109c.json" if SEG_B else ""))
