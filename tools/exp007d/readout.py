"""EXP-007d readout (computes only; the reading rules are in exp/queue/EXP-007d.md and DECISIONS D-110 / D-113, fixed
before any scoring). Same candidate pool, pass rule, draws and bootstrap as A1 / EXP-007b / EXP-007c / D-105:
A1 candidates() (k 16, missing drop), one numpy default_rng(20261010) stream over the sorted tasks, per task b4 then b8
(200 subsets each, without replacement), b16 = the whole pool; task bootstrap 10,000 resamples, seed 0 (A1.boot_idx).
Selectors on the controlled pool (sel / test):
  measure S1 S2 S3 vlm397 vlm61 wmr random ideal   tools/exp007b/readout.py picks() unchanged: S2 / S3 judge
        gpt-6.1-sol v0 (007b's chosen judge, judge_choice.json); vlm61 = EXP-007 6.1 low, exp/results/EXP-007/
        sel_scores_ctl_low.jsonl (sel) / test_scores_ctl.jsonl (test), unparsable = tie (as 007b / 007c / D-105).
  G selectors, one per score file <scores_dir>/scores_<split>_<config>[_u60].jsonl (geophys_score.py combine): the
        lowest score wins; ties -> expected pass over the tied set (D-032). Tie key: gens* = the integer rank sum
        round(15 * S) (geophys z_rank gives rank / 15 in float32, so equal rank sums can differ in the last float32
        bits after fusion); gdef* = the score rounded to 9 decimals (float64 mean of percentiles). A clip with no
        score (missing clip, NaN, inf) is tied with the best score of the subset (spec: a missing one counts as a tie; = D-032's rule
        for unparsable replies).
VOneNet seeds (D-110 addenda 4 and 5): a score file with per-seed scores (seed_scores, VOneNet seeds 0-7) gives two
  versions of its configuration: the 8-seed average = the file's `score` (per clip the mean over the seeds of its fused
  score) with its `tie_key` (sum over seeds of the integer rank sums), selector <config>; and seed 0 (= the released
  code's default) = seed_scores["0"] with the single-seed tie key round(15 S_0), selector <config>@s0. G-def* have no
  VOneNet member: seed-invariant, both versions are the file score (selector <config>). Which version x configuration
  is the formal G is chosen on the selection set (addendum 5, below); every version of a configuration gets the same
  paired differences / recovery / D-105 rows (the formal one is marked, the others are report only). Seeds 1-7,
  <config>@s<seed>, appear only in `vone_seed_range` (pass rate per seed, min / max, measure - G per seed at b8). No G
  selector draws from the random stream, so the shared selectors and the reproduction checks are unchanged.
T2V pool (EXP-002 test, report only): A1 candidates() on the meas / gate / wmrL files inside the 20 t2v_<P>_out.tar
  (read in memory) + t2v/vlm_scores.jsonl, id {t}__t2v{k}; measure, vlm397 (A1 main: unparsable = -inf, ties
  expected), wmr, random, ideal as A1, plus G.
Spec readouts (all computed, none interpreted here):
  sel   per D-113 version (orig: gdef / gens; nov3: gdef_nov3 / gens_nov3; each version chooses on its own, D-113) the
        4 versions {seed 0, 8-seed average} x {G-def, G-ens} (D-110 addendum 5, replacing addendum 4's fixed average):
        the highest b8 pass rate is the formal G, the other three are report only on the test set. Compared on the b8
        means rounded to 4 decimals, as reported (007b judge_choice.json precedent); exact means recorded too. Ties ->
        the first in the preference order CONFIG_TIE_ORDER x SEED_TIE_ORDER = G-def before G-ens (spec: "if equally high, use
        G-def"), then the 8-seed average before seed 0 (not in spec / DECISIONS: an implementation choice, the average was
        addendum 4's main version; flip SEED_TIE_ORDER to change it). -> config_choice.json: per version the 4 rows,
        the winner (`chosen` = its config, read by geophys_node.sh and geophys_score.py primary; `seed_version`,
        `selector`). The sel numbers are reported only.
  test  main: measure - G (b8), G = the main version's formal G (D-113: orig if its test scores (chosen config) were
        complete before 2026-10-18T00:00Z, else nov3; --main_version overrides, recorded). `versions`: all 4 versions
        of each version with the formal one marked, the rest report only. Same-basis report for every version: G-random,
        G-wmr, G-vlm61, G-S3, b4 / b16, single / composite, per phenomenon, fail decomposition (007b CATS = D-101:
        unmeasurable / out of tolerance / gate), ideal-gain recovery; D-105 item 1: the 240 single-phenomenon tasks,
        G's picks judged by m-ind (gate AND m-ind-v1.1 within tolerance of the hidden reference,
        tools/exp006c/summary.py ind_ok), and measure - G under m-ind (and m0.1.4). u60 sensitivity (if its scores
        exist): G_u60 (same seed version as G) and measure - G_u60, G_u60 - G, report only.
  t2v   G - random, G - vlm397, measure - G, b4 / b8 / b16, both D-113 versions (formal G; the other seed version of the
        same file report only).
Reproduction checks (run every time; any mismatch -> exit 2 after writing): per-task values and means / CIs of the shared
  selectors equal to EXP-007c selector_sel (sel), EXP-007b readout_wmr selector_test + A1 a1_ctl + D-105
  selectors_mind (test), A1 a1_t2v (t2v).
usage: python3 tools/exp007d/readout.py --split sel|test|t2v [--scores_dir CK/EXP-007d] [--out_dir exp/results/EXP-007d]
"""
import argparse
import collections
import glob
import hashlib
import importlib.util
import json
import math
import os
import sys
import tarfile
import time

import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
C2 = f"{CK}/EXP-002"
DATA = os.path.join(PV, "data", "physspec", "v1")


def _load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


R7 = _load("e7d_exp007b_readout", f"{PV}/tools/exp007b/readout.py")   # puts exp002/sel, exp002 and code on sys.path
A1 = R7.A1
from srm.consts import PRIMARY  # noqa: E402
from srm import wmr_rule as WR  # noqa: E402  (WMReward: smallest score wins; WMR_RULE=max_legacy reproduces pre-11-03-fix results)
from srm.tolerance import scaled_err, within  # noqa: E402

DRAW_SEED, DRAWS, BS = 20261010, 200, (4, 8, 16)
CATS, fail_cat = R7.CATS, R7.fail_cat
BASE_CTL = ["measure", "S1", "S2", "S3", "vlm397", "vlm61", "wmr", "random"]       # + G..., ideal
BASE_T2V = ["measure", "vlm397", "wmr", "random"]
VERSIONS = {"orig": ("gdef", "gens"), "nov3": ("gdef_nov3", "gens_nov3")}        # (G-def, G-ens) per D-113 version
# D-110 addendum 5: preference order when b8 ties on the selection set. Configs: G-def first (spec); seed versions: the
# 8-seed average first (runner's choice, not in spec / DECISIONS; addendum 4 made it the main version).
CONFIG_TIE_ORDER = (0, 1)                 # index into VERSIONS[v]: G-def, then G-ens
SEED_TIE_ORDER = ("avg8", "seed0")
VLM61 = {"sel": f"{PV}/exp/results/EXP-007/sel_scores_ctl_low.jsonl", "test": f"{PV}/exp/results/EXP-007/test_scores_ctl.jsonl"}
S2_JUDGE, S2_VERSION = "gpt-6.1-sol", "v0"
MIND = f"{CK}/EXP-006c/mind_test_p15.jsonl"
TASKS_240 = f"{C2}/test/tasks_noC3.txt"
D113_DEADLINE = "2026-10-18T00:00:00Z"


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def wjson(p, obj):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(p + ".tmp", p)


def wlines(p, rows):
    os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
    with open(p + ".tmp", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(p + ".tmp", p)


def task_ids(path):
    return sorted(json.load(open(l.strip()))["task_id"] for l in open(path) if l.strip())


def jl(path, keep=lambda r: True, key="video_id"):
    out = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            if keep(r):
                out[r[key]] = r              # later rows override earlier ones (007b / 007c rule)
    return out


# ------------------------------------------------------------------------------------------------------ pools --
def ctl_pool(split):
    """controlled pool with every per-clip field of EXP-007b's readout main() (re-created line by line as in
    tools/d105/common.py build_pool) + m-ind on the 240 single-phenomenon test tasks."""
    a = argparse.Namespace(split=split, data=DATA, k=16, id_fmt="{t}__ctl{k}", missing="drop", prefix=[])
    D = f"{C2}/{split}/ctl"
    rd = R7.rd
    inputs = {"meas": f"{D}/meas_ctl.jsonl", "gate": f"{D}/gate_ctl.jsonl", "wmr": f"{D}/wmrL_ctl.jsonl",
              "vlm397": f"{D}/vlm_scores.jsonl", "items": f"{D}/items.jsonl", "vlm61": VLM61[split],
              "s2": f"{PV}/exp/results/EXP-007b/judge_calls_{split}.jsonl", "tasks": f"{C2}/{split}/tasks_all.txt"}
    meas, gate, wmr, vlm = rd([inputs["meas"]]), rd([inputs["gate"]]), rd([inputs["wmr"]]), rd([inputs["vlm397"]])
    items = {json.loads(l)["video_id"]: json.loads(l) for l in open(inputs["items"]) if l.strip()}
    v61 = jl(inputs["vlm61"])
    s2 = jl(inputs["s2"], lambda r: r.get("kind") == "formal" and r["judge"] == S2_JUDGE and r.get("version") == S2_VERSION
            and r["split"] == split)
    sc = R7.sim_check(split, items)
    tasks = task_ids(inputs["tasks"])
    mind, keep = None, set()
    if split == "test":
        S6 = _load("e7d_exp006c_summary", f"{PV}/tools/exp006c/summary.py")
        inputs.update(mind=MIND, tasks_240=TASKS_240)
        mind = {}
        for l in open(MIND):
            if l.strip():
                r = json.loads(l)
                mind[r["video_id"]] = {"quantities": r.get("quantities")}
        keep = set(task_ids(TASKS_240))
    pools, n_mind_missing = {}, 0
    for t in tasks:
        C = A1.candidates(a, t, meas, gate, wmr, vlm)
        sp = t.split("-")[1]
        vis = json.load(open(os.path.join(DATA, "visible", sp, t + ".json")))
        tgt = {x["name"]: x["value"] for x in vis["targets"]}
        hkq = json.load(open(os.path.join(DATA, "hidden", sp, t + ".json")))["key_quantities"]
        for c in C:
            mq = (meas.get(c["video_id"]) or {}).get("quantities") or {}
            c["within_all"] = all((mq.get(n) or {}).get("status") == "ok" and within(n, (mq.get(n) or {}).get("value"), hkq[n])
                                  for n in PRIMARY[c["phenomenon"]])
            phen = c["phenomenon"]
            kq = sc[c["video_id"]]["kq"]
            c["s1"] = max(scaled_err(n, kq.get(n), tgt[n]) for n in PRIMARY[phen]) if kq else math.inf
            c["s1_in"] = bool(kq) and all(within(n, kq.get(n), tgt[n]) for n in PRIMARY[phen])
            r61 = v61.get(c["video_id"]) or {}
            c["vlm61"], c["vlm61_err"] = r61.get("vlm_score"), bool(r61.get("error")) or not r61
            r2 = s2.get(c["video_id"]) or {}
            c["s2"], c["s2_err"] = r2.get("s2_score"), bool(r2.get("error")) or not r2
            if t in keep:
                rec = mind.get(c["video_id"])
                n_mind_missing += rec is None
                c["mind"] = bool(c["gate"] and S6.ind_ok(rec, t, phen))
            else:
                c["mind"] = None
        pools[t] = C
    info = {"inputs": {k: {"path": v, "md5": md5(v)} for k, v in inputs.items()}, "mind_records_missing_240": n_mind_missing,
            "n_tasks_240": len(keep)}
    return tasks, pools, keep, info


def t2v_pool():
    """EXP-002 test T2V pool as A1's T2V readout built it: meas / gate / wmrL rows from the 20 t2v_<P>_out.tar (in
    memory, nothing unpacked), vlm_scores.jsonl, A1 candidates() with id {t}__t2v{k}, missing drop."""
    a = argparse.Namespace(split="test", data=DATA, k=16, id_fmt="{t}__t2v{k}", missing="drop", prefix=[])
    meas, gate, wmr, dup = {}, {}, {}, collections.Counter()
    tars = sorted(glob.glob(f"{C2}/test/t2v/t2v_*_out.tar"))
    for tp in tars:
        with tarfile.open(tp) as tf:
            for m in tf.getmembers():
                b = os.path.basename(m.name)
                if not b.endswith(".jsonl"):
                    continue
                kind = "meas" if b.startswith("meas_") else "gate" if b.startswith("gate_") else "wmr" if b.startswith("wmrL_") else None
                if kind is None:
                    continue
                tgt = {"meas": meas, "gate": gate, "wmr": wmr}[kind]
                for l in tf.extractfile(m).read().decode().splitlines():
                    if l.strip():
                        d = json.loads(l)
                        dup[kind] += d["video_id"] in tgt
                        tgt[d["video_id"]] = d
    vpath = f"{C2}/test/t2v/vlm_scores.jsonl"
    vlm = R7.rd([vpath])
    tasks = task_ids(f"{C2}/test/tasks_all.txt")
    pools = {t: A1.candidates(a, t, meas, gate, wmr, vlm) for t in tasks}
    info = {"inputs": {"out_tars": {os.path.basename(t): md5(t) for t in tars}, "vlm397": {"path": vpath, "md5": md5(vpath)}},
            "duplicate_rows": dict(dup), "n_meas": len(meas), "n_gate": len(gate), "n_wmr": len(wmr)}
    return tasks, pools, set(), info


# ---------------------------------------------------------------------------------------------------- G scores --
def gkey(x, name="gdef"):
    """tie key of one G score (see the module docstring); None = no score."""
    if x is None or not math.isfinite(x):
        return None
    return int(round(15 * float(x))) if name.startswith("gens") else round(float(x), 9)


def row_key(r, name):
    """the row's tie key: the explicit tie_key (multi-seed gens rows: sum over seeds of the integer rank sums) when the
    score is finite, else gkey(score) (one seed: identical to tie_key)."""
    x = r.get("score")
    if r.get("tie_key") is not None and x is not None and math.isfinite(x):
        return int(r["tie_key"])
    return gkey(x, name)


def load_g(scores_dir, split, name):
    """name = config or config_u60 -> ({video_id: tie key or None}, info)"""
    p = os.path.join(scores_dir, f"scores_{split}_{name}.jsonl")
    if not os.path.exists(p):
        return None, None
    rows = jl(p)
    vals = {v: row_key(r, name) for v, r in rows.items()}
    info = {"path": p, "md5": md5(p), "rows": len(rows), "no_score": sum(v is None for v in vals.values()),
            "scored_at_max": max((r.get("scored_at") or "") for r in rows.values()) if rows else None,
            "frames": sorted({r.get("frames") for r in rows.values()}), "geophys": sorted({r.get("geophys") for r in rows.values()}),
            "vone_seeds": sorted({json.dumps(r.get("vone_seeds")) for r in rows.values()})}
    return vals, info


def load_g_seeds(scores_dir, split, name):
    """{seed: {video_id: tie key of that seed's own score}} when the file has more than one VOneNet seed, else {}."""
    p = os.path.join(scores_dir, f"scores_{split}_{name}.jsonl")
    if not os.path.exists(p):
        return {}
    rows = jl(p)
    seeds = {tuple(r.get("vone_seeds") or ()) for r in rows.values() if not r.get("missing")}
    if len(seeds) != 1 or len(next(iter(seeds))) < 2:
        return {}
    return {s: {v: gkey((r.get("seed_scores") or {}).get(str(s)), name) for v, r in rows.items()} for s in next(iter(seeds))}


def seed_layout(info):
    """VOneNet seeds of a score file (load_g info): None = no VOneNet member (G-def*: seed-invariant), else the one list
    of seeds its rows carry."""
    s = {tuple(x) for x in (json.loads(y) for y in info["vone_seeds"]) if x is not None}
    if not s:
        return None
    if len(s) > 1:
        raise SystemExit(f"{info['path']}: rows carry different VOneNet seed lists {sorted(s)}")
    return list(next(iter(s)))


def version_selectors(c, info):
    """D-110 addendum 5: {seed version: selector name or None} for the score file of config c (incl. <config>_u60).
    No VOneNet member -> both = c (seed-invariant); several seeds -> avg8 = c (the file score, mean over its seeds),
    seed0 = c@s0 (load_g_seeds); one seed s -> seed0 = c if s == 0, no average."""
    seeds = seed_layout(info)
    if seeds is None:
        return {"avg8": c, "seed0": c}
    if len(seeds) > 1:
        return {"avg8": c, "seed0": f"{c}@s0" if 0 in seeds else None}
    return {"avg8": None, "seed0": c if seeds == [0] else None}


def version_order(v):
    """the 4 version keys '<seed version>/<config>' of D-113 version v, in tie-preference order."""
    return [f"{sv}/{VERSIONS[v][i]}" for i in CONFIG_TIE_ORDER for sv in SEED_TIE_ORDER]


def choose_version(b8, order):
    """b8 {version key: b8 pass rate, None = not available}; order = keys in tie-preference order. The highest b8
    compared on round(., 4) wins, ties -> the first in `order`. -> (winner key or None, keys tied at the max)."""
    av = [k for k in order if b8.get(k) is not None]
    if not av:
        return None, []
    top = max(round(b8[k], 4) for k in av)
    tied = [k for k in av if round(b8[k], 4) == top]
    return tied[0], tied


def formal(choice, v, vsel):
    """(config, seed version, selector on this split or None) of D-113 version v's formal G. A choice file written
    before addendum 5 has no seed_version: its G was the file score (addendum 4's 8-seed average)."""
    cv = choice.get(v) or {}
    c = cv.get("chosen")
    if c is None:
        return None, None, None
    sv = cv.get("seed_version", "avg8")
    return c, sv, (vsel.get(c) or {}).get(sv)


def g_is(c, sv, ginfo):
    if seed_layout(ginfo[c]) is None:
        return "single score: no VOneNet member, seed 0 == 8-seed average (seed-invariant)"
    return ("8-seed-averaged version (file score)" if sv == "avg8" else "VOneNet seed 0 (= released-code default), "
            "seed_scores['0']") + "; chosen on the selection set (D-110 addendum 5)"


def versions_block(choice, vsel, variants, ginfo):
    """D-110 addendum 5 on test / t2v: per D-113 version its 4 versions, the formal G marked, the other three report
    only; b4 / b8 / b16 pass rates and every b8 paired difference of each (selector None = no score file here)."""
    out = {}
    for v in VERSIONS:
        if v not in choice:
            continue
        g, sv_w, gs = formal(choice, v, vsel)
        tab = {}
        for key in version_order(v):
            sv, c = key.split("/")
            sname = (vsel.get(c) or {}).get(sv)
            f = c == g and sv == sv_w
            e = {"seed_version": sv, "config": c, "selector": sname, "formal": f, "role": "formal G" if f else "report only",
                 "available": sname is not None, "seed_invariant": seed_layout(ginfo[c]) is None if c in ginfo else None,
                 "sel_b8": (((choice[v].get("versions") or {}).get(key)) or {}).get("b8")}
            if sname is not None:
                e.update({f"b{b}": variants[f"b{b}"]["selectors"][sname] for b in BS})
                e["paired_diff_b8"] = {k: d for k, d in variants["b8"]["paired_diff"].items() if sname in k.split("-")}
            tab[key] = e
        out[v] = {"formal": {"config": g, "seed_version": sv_w, "selector": gs}, "table": tab}
    return out


def uniq(xs):
    out = []
    for x in xs:
        if x is not None and x not in out:
            out.append(x)
    return out


def tie_low(S, name):
    """lowest G score wins; a clip without a score ties with the best score; the tied set (expected over it)."""
    ok = [c[name] for c in S if c[name] is not None]
    best = min(ok) if ok else None
    return [c for c in S if c[name] is None or c[name] == best]


def picks_ctl(S, gs):
    out = R7.picks(S)
    for g in gs:
        out[g] = tie_low(S, g)
    return out


def picks_t2v(S, gs):
    m = min(S, key=lambda c: (c["sel_measure"], -c["conf"], c["k"]))                  # A1 measure rule
    vs = [c["vlm"] if c["vlm"] is not None else -math.inf for c in S]                   # A1 397B, unparsable = -inf
    w = max(S, key=lambda c: WR.key(c["wmr"], c["k"]))
    out = {"measure": [m], "vlm397": [c for c, v in zip(S, vs) if v == max(vs)], "wmr": [w], "random": S}
    for g in gs:
        out[g] = tie_low(S, g)
    return out


def values(S, gs, pick_fn, with_mind):
    vals, fails, vm = {}, {}, {}
    for s, T in pick_fn(S, gs).items():
        vals[s] = float(np.mean([c["pass"] for c in T]))
        fails[s] = {k: float(np.mean([fail_cat(c) == k for c in T])) for k in CATS} if "within_all" in T[0] else None
        if with_mind:
            vm[s] = float(np.mean([c["mind"] for c in T]))
    vals["ideal"] = float(any(c["pass"] for c in S))
    if with_mind:
        vm["ideal"] = float(any(c["mind"] for c in S))
    return vals, fails, vm


def run_stream(tasks, pools, keep, gs, pick_fn, sel_names):
    rng = np.random.default_rng(DRAW_SEED)
    rows = []
    for t in tasks:
        C, wm = pools[t], t in keep
        row = {"task_id": t, "phenomenon": C[0]["phenomenon"] if C else None, "composite": t.startswith("C"),
               "n_cands": len(C), "n_pass": sum(c["pass"] for c in C)}
        for b in BS:
            name = f"b{b}"
            if b >= len(C):
                vals, fails, vm = values(C, gs, pick_fn, wm)
            else:
                acc = {s: 0.0 for s in sel_names}
                facc = {s: {k: 0.0 for k in CATS} for s in sel_names if s != "ideal"}
                macc = {s: 0.0 for s in sel_names}
                has_f = True
                for _ in range(DRAWS):
                    S = [C[i] for i in sorted(rng.choice(len(C), size=b, replace=False))]
                    v1, f1, m1 = values(S, gs, pick_fn, wm)
                    for s, v in v1.items():
                        acc[s] += v
                    for s, d in f1.items():
                        if d is None:
                            has_f = False
                            continue
                        for k, v in d.items():
                            facc[s][k] += v
                    for s, v in m1.items():
                        macc[s] += v
                vals = {s: v / DRAWS for s, v in acc.items()}
                fails = {s: {k: v / DRAWS for k, v in d.items()} for s, d in facc.items()} if has_f else None
                vm = {s: v / DRAWS for s, v in macc.items()} if wm else {}
            row[name] = vals
            if fails is not None and all(v is not None for v in fails.values()):
                row[name + "_fail"] = fails
            if wm:
                row[name + "_mind"] = vm
        rows.append(row)
    return rows


def mean_ci(x, idx):
    return {"mean": round(float(np.mean(x)), 4), "ci95": A1.ci(x, idx)}


def summarise(rows, sel_names, diffs, recov, idx):
    res = {}
    for b in BS:
        name = f"b{b}"
        V = {"b": b, "selectors": {s: mean_ci([r[name][s] for r in rows], idx) for s in sel_names}, "paired_diff": {}}
        for s1, s2 in diffs:
            V["paired_diff"][f"{s1}-{s2}"] = mean_ci([r[name][s1] - r[name][s2] for r in rows], idx)
        if all(name + "_fail" in r for r in rows):
            V["fail_decomposition"] = {s: {"fail": round(1 - V["selectors"][s]["mean"], 4),
                                           **{k: round(float(np.mean([r[name + "_fail"][s][k] for r in rows])), 4) for k in CATS}}
                                       for s in sel_names if s != "ideal"}
        for s in recov:
            V[f"recovery_{s}"] = A1.recovery([r[name][s] for r in rows], [r[name]["random"] for r in rows],
                                             [r[name]["ideal"] for r in rows], idx)
        res[name] = V
    return res


def groups(rows, sel_names):
    def group(key_fn):
        out = {}
        for g in sorted({key_fn(r) for r in rows}):
            P = [r for r in rows if key_fn(r) == g]
            out[str(g)] = {"n_tasks": len(P), **{f"b{b}": {s: round(float(np.mean([r[f'b{b}'][s] for r in P])), 4)
                                                          for s in sel_names} for b in BS}}
        return out
    return group(lambda r: r["phenomenon"]), group(lambda r: "composite" if r["composite"] else "single")


# ------------------------------------------------------------------------------------------------- checks --
def check_tasks(rows, ref_path, mapping, with_fail):
    """per-task identity: our rows vs a reference _tasks.jsonl, selectors mapped ours -> theirs; max abs diff."""
    ref = jl(ref_path, key="task_id")
    d, n = 0.0, 0
    for r in rows:
        q = ref.get(r["task_id"])
        if q is None:
            return {"ref": ref_path, "missing_task": r["task_id"], "ok": False}
        for b in BS:
            for s, s2 in mapping.items():
                d = max(d, abs(r[f"b{b}"][s] - q[f"b{b}"][s2]))
                n += 1
                if with_fail and s != "ideal":
                    for k in CATS:
                        d = max(d, abs(r[f"b{b}_fail"][s][k] - q[f"b{b}_fail"][s2][k]))
    return {"ref": os.path.relpath(ref_path, PV) if ref_path.startswith(PV) else ref_path, "n_values": n,
            "per_task_max_abs_diff": d, "ok": d == 0.0 and len(ref) == len(rows)}


def check_summary(res, ref_path, mapping, diffs_map=()):
    J = json.load(open(ref_path))
    ok = True
    for b in BS:
        V, W = res[f"b{b}"], J["variants"][f"b{b}"]
        for s, s2 in mapping.items():
            ok &= V["selectors"][s] == W["selectors"][s2]
        for ours, theirs in diffs_map:
            ok &= V["paired_diff"][ours] == W["paired_diff"][theirs]
        if "fail_decomposition" in W and "fail_decomposition" in V:
            for s, s2 in mapping.items():
                if s != "ideal":
                    ok &= V["fail_decomposition"][s] == W["fail_decomposition"][s2]
    return {"ref": os.path.relpath(ref_path, PV) if ref_path.startswith(PV) else ref_path, "means_cis_identical": bool(ok)}


# ------------------------------------------------------------------------------------------------------- main --
def gen_diffs(g, base):
    return [("measure", g)] + [(g, s) for s in base]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["sel", "test", "t2v"])
    ap.add_argument("--scores_dir", default=f"{CK}/EXP-007d")
    ap.add_argument("--out_dir", default=f"{PV}/exp/results/EXP-007d")
    ap.add_argument("--main_version", default="auto", choices=["auto", "orig", "nov3"])
    a = ap.parse_args()
    t0 = time.time()
    split = a.split
    pool_split = "test" if split == "t2v" else split
    tasks, pools, keep, info = t2v_pool() if split == "t2v" else ctl_pool(split)
    # which G configurations
    choice_path = os.path.join(a.out_dir, "config_choice.json")
    if split == "sel":
        cfgs = [c for v in VERSIONS.values() for c in v]
    else:
        if not os.path.exists(choice_path):
            sys.exit(f"{choice_path} missing: run --split sel first")
        choice = json.load(open(choice_path))
        # D-110 addendum 5: every configuration of a chosen version whose score file exists (test: both orig configs ->
        # its 4 versions; t2v: the winners only), each read as all its seed versions
        cfgs = [c for v in VERSIONS if v in choice for c in VERSIONS[v]]
    gnames, ginfo, seednames, seedmap = [], {}, [], {}
    for c in cfgs + ([f"{c}_u60" for c in cfgs] if split == "test" else []):
        vals, gi = load_g(a.scores_dir, split, c)
        if vals is None:
            continue
        gnames.append(c)
        ginfo[c] = gi
        n_pool = 0
        for C in pools.values():
            for cl in C:
                cl[c] = vals.get(cl["video_id"])
                n_pool += 1
        gi["pool_clips_without_score"] = sum(cl[c] is None for C in pools.values() for cl in C)
        gi["pool_clips"] = n_pool
        for sd, sv in load_g_seeds(a.scores_dir, split, c).items():      # D-110 addendum 4: one selector per VOneNet seed
            nm = f"{c}@s{sd}"
            seednames.append(nm)
            seedmap.setdefault(c, []).append((sd, nm))
            for C in pools.values():
                for cl in C:
                    cl[nm] = sv.get(cl["video_id"])
    if not gnames:
        print(json.dumps({"warning": "no G score files found", "scores_dir": a.scores_dir, "split": split}))
    base = BASE_T2V if split == "t2v" else BASE_CTL
    sel_names = base[:-1] + gnames + seednames + ["random", "ideal"]
    pick_fn = picks_t2v if split == "t2v" else picks_ctl
    rows = run_stream(tasks, pools, keep, gnames + seednames, pick_fn, sel_names)
    idx = A1.boot_idx(len(rows))
    vsel = {c: version_selectors(c, ginfo[c]) for c in gnames}          # D-110 addendum 5: seed versions per file
    main_g = [g for g in gnames if not g.endswith("_u60")]
    vmain = uniq(vsel[c][sv] for c in main_g for sv in SEED_TIE_ORDER)  # every version selector (no seeds 1-7)
    vu60 = uniq(vsel[c][sv] for c in gnames if c.endswith("_u60") for sv in SEED_TIE_ORDER)
    if split == "t2v":
        diffs = [d for g in vmain for d in [(g, "random"), (g, "vlm397"), ("measure", g)]]
    else:
        diffs = [d for g in vmain for d in gen_diffs(g, ["random", "wmr", "vlm61", "S3"])]
        for c in gnames:
            if c.endswith("_u60") and c[:-4] in vsel:
                diffs += uniq(d for sv in SEED_TIE_ORDER if vsel[c][sv] and vsel[c[:-4]][sv]
                              for d in [("measure", vsel[c][sv]), (vsel[c][sv], vsel[c[:-4]][sv])])
    res = {"split": split, "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "n_tasks": len(rows),
           "n_clips": sum(len(C) for C in pools.values()), "draws": DRAWS, "draw_seed": DRAW_SEED, "n_boot": A1.NBOOT,
           "boot_seed": 0, "selectors": sel_names, "g_scores": ginfo, "pool": info, "tie_rule": "lowest G score wins; "
           "ties (gens*: integer rank sum round(15 S); gdef*: round(score, 9)) -> expected; no score -> tied with the best (D-032)"}
    res["variants"] = summarise(rows, sel_names, diffs, ([] if split == "t2v" else ["measure"] + vmain + vu60), idx)
    res["per_phenomenon"], res["single_vs_composite"] = groups(rows, sel_names)
    vr = {}
    for c in gnames:
        if c not in seedmap:
            vr[c] = {"vone_seeds": ginfo[c]["vone_seeds"], "per_seed": None,
                     "note": "no per-seed scores in the file (one VOneNet seed, or no VOneNet member: G-def is seed-invariant)"}
            continue
        e = {"G": "G_averaged = the file score (mean over the seeds); seed 0 = per_seed['0'] (selector <config>@s0); "
                  "which version is the formal G: config_choice.json (D-110 addendum 5)", "seeds": [sd for sd, _ in seedmap[c]]}
        for b in BS:
            S = res["variants"][f"b{b}"]["selectors"]
            ps = {str(sd): S[nm]["mean"] for sd, nm in seedmap[c]}
            e[f"b{b}"] = {"G_averaged": S[c]["mean"], "per_seed": ps, "min": min(ps.values()), "max": max(ps.values())}
        if "measure" in sel_names:
            md = {str(sd): round(float(np.mean([r["b8"]["measure"] - r["b8"][nm] for r in rows])), 4) for sd, nm in seedmap[c]}
            e["measure_minus_G_b8"] = {"G_averaged": round(float(np.mean([r["b8"]["measure"] - r["b8"][c] for r in rows])), 4),
                                       "per_seed": md, "min": min(md.values()), "max": max(md.values())}
        vr[c] = e
    res["vone_seed_range"] = vr
    if split != "sel":
        res["versions"] = versions_block(choice, vsel, res["variants"], ginfo)
    checks = {}
    if split == "sel":
        m7c = {"measure": "measure", "S1": "S1", "S2": "S2J1", "S3": "S3J1", "vlm397": "vlm397", "vlm61": "vlm61",
               "wmr": "wmr", "random": "random", "ideal": "ideal"}
        checks["vs_exp007c_sel_tasks"] = check_tasks(rows, f"{PV}/exp/results/EXP-007c/selector_sel_tasks.jsonl", m7c, True)
        checks["vs_exp007c_sel"] = check_summary(res["variants"], f"{PV}/exp/results/EXP-007c/selector_sel.json", m7c)
        # D-110 addendum 5: per D-113 version (each on its own), the 4 versions {seed 0, 8-seed average} x {G-def,
        # G-ens}; the highest selection-set b8 is the formal G (spec rule), the other three report only on test
        choice = {"rule": "EXP-007d + D-110 addendum 5: per D-113 version (orig, nov3; each chooses on its own), the 4 "
                          "versions {VOneNet seed 0 (= released-code default), 8-seed average} x {G-def, G-ens}; the "
                          "highest selection-set b8 pass rate is the formal G, the other three are report only on the "
                          "test set. Compared on the b8 means rounded to 4 decimals as reported (007b judge_choice.json "
                          "precedent). Ties -> the first in preference_order: G-def before G-ens (spec: equal -> G-def), "
                          "then the 8-seed average before seed 0 (runner's choice, not in spec / DECISIONS: addendum 4's "
                          "main version). G-def has no VOneNet member: its seed 0 and 8-seed average are the same score.",
                  "config_tie_order": [("G-def", "G-ens")[i] for i in CONFIG_TIE_ORDER], "seed_tie_order": list(SEED_TIE_ORDER),
                  "when": res["when"], "selector_file": "selector_sel.json"}
        V8 = res["variants"]["b8"]["selectors"]
        for v, (gd, ge) in VERSIONS.items():
            if not (gd in gnames and ge in gnames):
                continue
            order, tab, b8m = version_order(v), {}, {}
            for key in order:
                sv, c = key.split("/")
                sname = vsel[c][sv]
                e = {"seed_version": sv, "config": c, "selector": sname, "available": sname is not None,
                     "vone_seeds": seed_layout(ginfo[c]), "seed_invariant": seed_layout(ginfo[c]) is None}
                if sname is not None:
                    e.update({f"b{b}": res["variants"][f"b{b}"]["selectors"][sname]["mean"] for b in BS})
                    e.update(b8_ci95=V8[sname]["ci95"], b8_exact=float(np.mean([r["b8"][sname] for r in rows])))
                tab[key] = e
                b8m[key] = e.get("b8")
            win, tied = choose_version(b8m, order)
            w = tab[win]
            choice[v] = {"versions": tab, "preference_order": order, "tied_at_max": tied,
                         "winner": {"key": win, "seed_version": w["seed_version"], "config": w["config"],
                                    "selector": w["selector"], "b8": w["b8"], "b8_exact": w["b8_exact"]},
                         "chosen": w["config"], "seed_version": w["seed_version"], "selector": w["selector"],
                         "b8": {gd: V8[gd]["mean"], ge: V8[ge]["mean"]},         # file scores (= the 8-seed averages)
                         "b8_exact": {c: float(np.mean([r["b8"][c] for r in rows])) for c in (gd, ge)},
                         "score_files": {gd: ginfo[gd]["md5"], ge: ginfo[ge]["md5"]}}
        res["config_choice"] = choice
        if any(v in choice for v in VERSIONS):
            wjson(choice_path, choice)
    if split == "test":
        m7b = {s: s for s in BASE_CTL + ["ideal"]}
        checks["vs_exp007b_test_tasks"] = check_tasks(
            rows, f"{PV}/exp/results/EXP-007b/readout_wmr/selector_test_gpt-6.1-sol_tasks.jsonl", m7b, True)
        checks["vs_exp007b_test"] = check_summary(
            res["variants"], f"{PV}/exp/results/EXP-007b/readout_wmr/selector_test_gpt-6.1-sol.json", m7b,
            [(f"{x}-{y}", f"{x}-{y}") for x, y in R7.DIFFS] if all(f"{x}-{y}" in res["variants"]["b8"]["paired_diff"]
                                                                   for x, y in R7.DIFFS) else ())
        mA1 = {"measure": "measure", "vlm397": "vlm", "wmr": "wmr", "random": "random", "ideal": "ideal"}
        checks["vs_a1_ctl_test_tasks"] = check_tasks(rows, f"{PV}/exp/results/EXP-002/test/a1_ctl_tasks.jsonl", mA1, False)
        checks["vs_a1_ctl_test"] = check_summary(res["variants"], f"{PV}/exp/results/EXP-002/test/a1_ctl.json", mA1)
        # D-105 item 1 block on the 240 single-phenomenon tasks
        R = [r for r in rows if r["task_id"] in keep]
        i240 = A1.boot_idx(len(R))
        d105 = {"n_tasks": len(R), "boot": "A1.boot_idx(240), seed 0", "variants": {}}
        dd = [("measure", "vlm61"), ("measure", "S3"), ("measure", "S1"), ("measure", "random")] + [("measure", g) for g in vmain + vu60]
        for b in BS:
            V = {"pass": {s: {"m014": mean_ci([r[f"b{b}"][s] for r in R], i240),
                              "mind": mean_ci([r[f"b{b}_mind"][s] for r in R], i240)} for s in sel_names},
                 "paired_diff_mind": {f"{x}-{y}": mean_ci([r[f"b{b}_mind"][x] - r[f"b{b}_mind"][y] for r in R], i240) for x, y in dd},
                 "paired_diff_m014": {f"{x}-{y}": mean_ci([r[f"b{b}"][x] - r[f"b{b}"][y] for r in R], i240) for x, y in dd}}
            d105["variants"][f"b{b}"] = V
        res["d105_item1"] = d105
        ref = jl(f"{PV}/exp/results/D-105/selectors_mind_tasks.jsonl", key="task_id")
        dm = 0.0
        for r in rows:
            q = ref[r["task_id"]]
            for b in BS:
                for s in BASE_CTL + ["ideal"]:
                    dm = max(dm, abs(r[f"b{b}"][s] - q[f"b{b}"]["m014"][s]))
                    if q[f"b{b}"]["mind"] is not None:
                        dm = max(dm, abs(r[f"b{b}_mind"][s] - q[f"b{b}"]["mind"][s]))
        J5 = json.load(open(f"{PV}/exp/results/D-105/selectors_mind.json"))
        ok5 = all(d105["variants"][f"b{b}"]["pass"][s] == J5["variants"][f"b{b}"]["pass"][s] for b in BS for s in BASE_CTL + ["ideal"])
        ok5 &= all(d105["variants"][f"b{b}"][f"paired_diff_{m}"][f"{x}-{y}"] == J5["variants"][f"b{b}"][f"paired_diff_{m}"][f"{x}-{y}"]
                   for b in BS for m in ("mind", "m014") for x, y in dd[:4])
        checks["vs_d105_selectors_mind"] = {"per_task_max_abs_diff": dm, "means_cis_diffs_identical": bool(ok5),
                                            "ok": dm == 0.0 and bool(ok5)}
        # D-113 main version
        choice = json.load(open(choice_path))
        ev = {}
        for v in VERSIONS:
            c = (choice.get(v) or {}).get("chosen")
            gi = ginfo.get(c) if c else None
            ev[v] = {"config": c, "test_scores": bool(gi), "complete": bool(gi) and gi["rows"] == len(rows) * 16,
                     "scored_at_max": gi["scored_at_max"] if gi else None}
        auto = "orig" if ev["orig"]["complete"] and (ev["orig"]["scored_at_max"] or "9") < D113_DEADLINE else "nov3"
        mv = auto if a.main_version == "auto" else a.main_version
        g, sv, gs = formal(choice, mv, vsel)
        res["main_readout"] = {"rule": "D-113: original version is the main readout if its test scores were complete "
                                       "before 2026-10-18T00:00Z, else the no-DINOv3 version; both reported. G = that "
                                       "version's formal G (D-110 addendum 5: selection-set winner among seed 0 / "
                                       "8-seed average x G-def / G-ens)",
                               "evidence": ev, "auto": auto, "main_version": mv, "override": a.main_version != "auto",
                               "config": g, "seed_version": sv, "selector": gs}
        if gs is not None and gs in sel_names:
            res["main_readout"]["measure-G_b8"] = res["variants"]["b8"]["paired_diff"][f"measure-{gs}"]
            res["main_readout"]["ci_low_gt_0"] = res["main_readout"]["measure-G_b8"]["ci95"][0] > 0
            res["main_readout"]["G_is"] = g_is(g, sv, ginfo)
            res["main_readout"]["vone_seed_range_b8"] = (res["vone_seed_range"][g].get("b8") if g in seedmap else None)
            gu = vsel.get(f"{g}_u60", {}).get(sv)
            if gu is not None:
                pdf = res["variants"]["b8"]["paired_diff"]
                res["main_readout"]["u60"] = {"selector": gu, "report_only": True, f"measure-{gu}_b8": pdf.get(f"measure-{gu}"),
                                              f"{gu}-{gs}_b8": pdf.get(f"{gu}-{gs}")}
    if split == "t2v":
        mA1 = {"measure": "measure", "vlm397": "vlm", "wmr": "wmr", "random": "random", "ideal": "ideal"}
        checks["vs_a1_t2v_tasks"] = check_tasks(rows, f"{PV}/exp/results/EXP-002/test/a1_t2v_tasks.jsonl", mA1, False)
        checks["vs_a1_t2v"] = check_summary(res["variants"], f"{PV}/exp/results/EXP-002/test/a1_t2v.json", mA1)
    res["checks"] = checks
    res["checks_ok"] = all(c.get("ok", c.get("means_cis_identical", True)) for c in checks.values())
    res["wall_s"] = round(time.time() - t0, 1)
    out = os.path.join(a.out_dir, f"selector_{split}.json")
    wjson(out, res)
    wlines(out.replace(".json", "_tasks.jsonl"), rows)
    short = {s: v["mean"] for s, v in res["variants"]["b8"]["selectors"].items()}
    print(json.dumps({"split": split, "out": out, "checks_ok": res["checks_ok"], "checks": checks, "b8": short,
                      "config_choice": res.get("config_choice"), "main_readout": res.get("main_readout")}, default=str))
    if not res["checks_ok"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
