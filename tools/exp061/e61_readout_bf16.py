#!/usr/bin/env python3
"""EXP-061 bf16 readout (11-05; five items in one batch). Hard tier = C2-sel 36 + t43hs 40 = 76 tasks, fixed denominator, m0.1.4 / g0.1, bootstrap over tasks 10,000 draws, default_rng(0), 95 % percentile.
bf16 planner set = C2-sel originals (CK/EXP-061/c2sel-<arm>, served bf16 TP8) + t43hs reruns (t43hs-bf16-<arm>); FP8 set = c2sel-fp8-<arm> + t43hs-<arm> (readout_20261104/scores). Reads only; writes OUT/readout_bf16.json + readout_bf16.md.
Items: (1) main table (R7 sim-only, R8 sim-only + measurement re-pick, R9 reconciliation, R10 Video-VLM, pools), (2) contrast 2 = R9 - R8 (and 1 = R9 - R7), (3) Indep (m-ind-v1.1; m-alt-v2 as second ruler) on the delivered clips, rule = e57_indep.classify,
(4) FP8 vs bf16 set on the same 76 tasks, (5) no-0024 sensitivity (C2-t43hs-0024 has no sim_ok root, D-321: main reading includes it). Missing clip / not delivered / not measurable = fail (fixed denominator).
usage: python3 tools/exp061/e61_readout_bf16.py OUT_DIR"""
import os, sys, json, glob, math, collections
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); E61 = f"{CK}/EXP-061"
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
S4 = f"{PV}/exp/results/EXP-061/readout_20261104/scores"; S5 = f"{PV}/exp/results/EXP-061/readout_20261105/scores"; P5 = f"{PV}/exp/results/EXP-061/readout_20261105/pools"
RO = f"{E61}/readout_clips_bf16"; RO8 = f"{E61}/readout_clips"
sys.path.insert(0, f"{PV}")
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import scaled_err, within  # noqa: E402
from srm import wmr_rule as WR  # noqa: E402
tid = lambda l: l.strip().rsplit("/", 1)[-1].removesuffix(".json")
S36 = [tid(l) for l in open(f"{E61}/c2sel/tasks_c2sel.txt") if l.strip()]; T40 = [tid(l) for l in open(f"{E61}/c2sel/tasks_t43hs.txt") if l.strip()]
ALL = S36 + T40; N0024 = "C2-t43hs-0024"; assert len(ALL) == 76
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
I_ALL = np.arange(76); I_S = np.arange(36); I_T = np.arange(36, 76); I_NO24 = np.array([i for i, t in enumerate(ALL) if t != N0024])


def per_task(path, tasks):
    by = collections.defaultdict(list)
    for r in jl(path): by[r["task_id"]].append(r)
    miss = [t for t in tasks if t not in by]; dup = [t for t in tasks if len(by.get(t, [])) > 1]
    if miss or dup: raise SystemExit(f"{path}: missing {miss[:4]} dup {dup[:4]}")
    return {t: by[t][0] for t in tasks}


def unmeas(r):
    return (not r["delivered"]) or (bool(r.get("gate_pass")) and (not r.get("per_quantity") or any(q.get("status") != "ok" for q in r["per_quantity"].values())))


def load_set(c2dir, t43dir, base4=True):
    a = per_task(f"{S4}/{c2dir}.jsonl", S36)
    a.update(per_task(f"{S4 if base4 else S5}/{t43dir}.jsonl", T40)); return a


def vec(rows, f): return np.array([float(f(rows[t])) for t in ALL])


def boot(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); n = len(a); idx = np.random.default_rng(0).integers(0, n, size=(10000, n)); d = a[idx].mean(1) - b[idx].mean(1)
    return {"diff": float(a.mean() - b.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "tasks": n}


def cmp3(a, b):
    return {lab: boot(a[ix], b[ix]) for lab, ix in (("all76", I_ALL), ("without_0024", I_NO24), ("c2sel36", I_S), ("t43hs40", I_T))}


def cellsum(p, u, calls, ix): return {"n": int(len(ix)), "pass": float(np.mean(p[ix])), "pass_k": float(np.sum(p[ix])), "unmeas": float(np.mean(u[ix])), "calls": calls}


# ---- agent rows, both planner sets
SETS = {"fp8": {"R7": ("c2sel-fp8-sim_only", "t43hs-sim_only"), "R9": ("c2sel-fp8-restricted", "t43hs-restricted"), "R10": ("c2sel-fp8-restricted_vlm_video", "t43hs-restricted_vlm_video")},
        "bf16": {"R7": ("c2sel-sim_only", "t43hs-bf16-sim_only"), "R9": ("c2sel-restricted", "t43hs-bf16-restricted"), "R10": ("c2sel-restricted_vlm_video", "t43hs-bf16-restricted_vlm_video")}}
AG = {}
for s, d in SETS.items():
    for r, (c2, t43) in d.items():
        rows = per_task(f"{S4}/{c2}.jsonl", S36); rows.update(per_task(f"{(S4 if s == 'fp8' else S5)}/{t43}.jsonl", T40)); AG[(s, r)] = rows
TAB = {}   # name -> dict(p, u, calls)
for (s, r), rows in AG.items():
    TAB[f"{r} ({s})"] = {"p": vec(rows, lambda x: bool(x["pass"])), "u": vec(rows, unmeas), "calls": float(np.mean([rows[t]["calls_used"] for t in ALL]))}


# ---- Codex + GPT-6 astra on the hard 76 (D-326): CK/EXP-007g/e7g-astra-hard-{c2sel36,t43hs}; last attempt per task (C2-t43hs-0027: attempt 0 cli_error, attempt 1 ok); not delivered = fail; infra-void episodes were rerun (void_infra/)
def astra_rows():
    out = {}
    for run, tasks in (("e7g-astra-hard-c2sel36", S36), ("e7g-astra-hard-t43hs", T40)):
        att = {}
        for l in open(f"{CK}/EXP-007g/{run}/demo_summary.jsonl"):
            if l.strip(): d = json.loads(l); att[d["episode_id"]] = d.get("attempt", 0)
        by = collections.defaultdict(list)
        for r in jl(f"{CK}/EXP-007g/{run}/scores.jsonl"): by[r["task_id"]].append(r)
        for t in tasks: out[t] = sorted(by[t], key=lambda x: att.get(x["episode_id"], 0))[-1]
    return out
_ar = astra_rows(); TAB["Codex + GPT-6 astra (hard 76)"] = {"p": vec(_ar, lambda x: bool(x["pass"])), "u": vec(_ar, unmeas), "calls": float(np.mean([_ar[t]["calls_used"] for t in ALL]))}

# ---- row 8 (bf16 set): the 8 candidate clips of each sim_only episode, picked by measurement (selector = t2v_select 'measure': lowest worst scaled error vs the VISIBLE targets, gate fail / unmeasurable last, ties higher confidence then lower k)
items = jl(f"{RO}/row8/items.jsonl"); meas = {}; gate = {}
for f in glob.glob(f"{RO}/row8/meas_*.jsonl"):
    for r in jl(f): meas[r["video_id"]] = r
for f in glob.glob(f"{RO}/row8/gate_*.jsonl"):
    for r in jl(f): gate[r["video_id"]] = r
byt = collections.defaultdict(list)
for it in items: byt[it["task_id"]].append(it)
r8p = np.zeros(76); r8u = np.ones(76); r8info = {}
for j, t in enumerate(ALL):
    its = sorted(byt.get(t, []), key=lambda x: x["video_id"])
    if not its: r8info[t] = "no candidates"; continue
    hid = json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json")); vis = json.load(open(f"{PV}/data/physspec/v1/visible/{t.split('-')[1]}/{t}.json"))
    kq = hid["key_quantities"]; tgt = {x["name"]: x["value"] for x in vis["targets"]}; ph = hid["phenomenon"]; cands = []
    for k, it in enumerate(its):
        m = meas.get(it["video_id"]) or {}; g = gate.get(it["video_id"]) or {}; q = m.get("quantities") or {}; gok = bool(g.get("pass")); ok = True; worst = 0.0; conf = 1.0
        for n in PRIMARY[ph]:
            qq = q.get(n) or {}; val = qq.get("value") if qq.get("status") == "ok" else None
            ok = ok and qq.get("status") == "ok" and within(n, val, kq[n]); worst = max(worst, scaled_err(n, val, tgt[n])); conf = min(conf, qq.get("confidence") or 0.0)
        cands.append({"k": k, "pass": bool(ok and gok), "meas": all((q.get(n) or {}).get("status") == "ok" for n in PRIMARY[ph]), "sel": worst if gok else math.inf, "conf": conf, "n_missing": int(it["video_id"] not in meas or it["video_id"] not in gate)})
    pick = min(cands, key=lambda c: (c["sel"], -c["conf"], c["k"])); r8p[j] = pick["pass"]; r8u[j] = not pick["meas"]
    r8info[t] = {"n": len(cands), "missing_rows": sum(c["n_missing"] for c in cands), "pick_k": pick["k"], "ideal": any(c["pass"] for c in cands)}
TAB["R8 sim-only + measurement re-pick (bf16)"] = {"p": r8p, "u": r8u, "calls": 8.0}
# row 8 on the FP8 set is not recomputed here (readout_20261104 does not carry it); R8 FP8 is reported by the earlier readout when it ran
ideal8 = np.array([float(r8info[t]["ideal"]) if isinstance(r8info[t], dict) else 0.0 for t in ALL])

# ---- pools (t2v_select clips files): T2V (C2-sel: original bf16-era VLM scores; t43hs: bf16 re-score), Controlled (C2-sel ctl: planner free; t43hs ctl: bf16 roots, when present)
def pool_arrays(files):
    by = collections.defaultdict(list)
    for f in files:
        p = f"{P5}/{f}_clips.jsonl"
        if os.path.exists(p):
            for c in jl(p): by[c["task_id"]].append(c)
    out = {k: np.zeros(76) for k in ("sp", "su", "vp", "vu", "wp", "wu", "mp", "mu", "ideal")}; have = np.zeros(76, bool)
    for j, t in enumerate(ALL):
        cs = by.get(t)
        if not cs:
            for k in out: out[k][j] = 1.0 if k.endswith("u") else 0.0
            continue
        assert len(cs) == 8, (t, len(cs)); have[j] = True
        out["sp"][j] = np.mean([c["pass"] for c in cs]); out["su"][j] = np.mean([not c["measurable"] for c in cs])
        vals = [c["vlm"] if c["vlm"] is not None else -math.inf for c in cs]; top = [c for c, v in zip(cs, vals) if v == max(vals)]
        out["vp"][j] = np.mean([c["pass"] for c in top]); out["vu"][j] = np.mean([not c["measurable"] for c in top])
        w = max(cs, key=lambda c: WR.key(c["wmr"], c["k"])); out["wp"][j] = w["pass"]; out["wu"][j] = not w["measurable"]
        m = min(cs, key=lambda c: (c["sel_measure"] if c["sel_measure"] is not None else math.inf, -c["conf"], c["k"])); out["mp"][j] = m["pass"]; out["mu"][j] = not m["measurable"]
        out["ideal"][j] = any(c["pass"] for c in cs)
    return out, have
res = {"definition": "bf16 set = C2-sel originals (bf16 TP8) + t43hs reruns (bf16 TP8); FP8 set = earlier readout_20261104 rows", "pools": {}}
for pn, files in (("T2V", ["t2v_c2sel", "t2v_t43hs_bf16"]), ("Controlled", ["ctl_c2sel_fp8", "ctl_t43hs_bf16"])):
    arr, have = pool_arrays(files); res["pools"][pn] = {"tasks_with_pool": int(have.sum())}
    if have.sum() < 76 and pn == "Controlled": res["pools"][pn]["note"] = "ctl_t43hs_bf16 not yet available: Controlled rows omitted"; continue
    TAB[f"{pn}, single sample"] = {"p": arr["sp"], "u": arr["su"], "calls": 1.0}
    if pn == "T2V": TAB[f"{pn}, best of 8 (VLM)"] = {"p": arr["vp"], "u": arr["vu"], "calls": 8.0}
    TAB[f"{pn}, best of 8 (WMReward)"] = {"p": arr["wp"], "u": arr["wu"], "calls": 8.0}
    TAB[f"{pn}, best of 8 (measurement) = oracle pick"] = {"p": arr["mp"], "u": arr["mu"], "calls": 8.0}
    TAB[f"{pn}, ideal (any of 8 passes)"] = {"p": arr["ideal"], "u": arr["mu"], "calls": 8.0}
res["table_1_main"] = {n: {lab: cellsum(v["p"], v["u"], v["calls"], ix) for lab, ix in (("all76", I_ALL), ("without_0024", I_NO24), ("c2sel36", I_S), ("t43hs40", I_T))} for n, v in TAB.items()}
R7, R9, R10, R8 = "R7 (bf16)", "R9 (bf16)", "R10 (bf16)", "R8 sim-only + measurement re-pick (bf16)"
res["contrast_1_R9_minus_R7_bf16"] = cmp3(TAB[R9]["p"], TAB[R7]["p"])
res["contrast_2_R9_minus_R8_bf16"] = cmp3(TAB[R9]["p"], TAB[R8]["p"])
res["extra_R8_minus_R7_bf16"] = cmp3(TAB[R8]["p"], TAB[R7]["p"]); res["extra_R9_minus_R10_bf16"] = cmp3(TAB[R9]["p"], TAB[R10]["p"])
res["row8_info"] = {"tasks_without_candidates": [t for t in ALL if not isinstance(r8info[t], dict)], "missing_meas_gate_rows": sum(v["missing_rows"] for v in r8info.values() if isinstance(v, dict)),
                    "ideal_pass_any_of_candidates": float(ideal8.mean())}
res["fp8_vs_bf16"] = {r: {"fp8": {"pass": float(TAB[f"{r} (fp8)"]["p"].mean()), "unmeas": float(TAB[f"{r} (fp8)"]["u"].mean())}, "bf16": {"pass": float(TAB[f"{r} (bf16)"]["p"].mean()), "unmeas": float(TAB[f"{r} (bf16)"]["u"].mean())},
                      "bf16_minus_fp8": cmp3(TAB[f"{r} (bf16)"]["p"], TAB[f"{r} (fp8)"]["p"])} for r in ("R7", "R9", "R10")}
res["fp8_vs_bf16_contrast1"] = {"fp8_R9_minus_R7": cmp3(TAB["R9 (fp8)"]["p"], TAB["R7 (fp8)"]["p"]), "bf16_R9_minus_R7": res["contrast_1_R9_minus_R7_bf16"]}

# ---- Indep (m-ind-v1.1 primary, m-alt-v2 second ruler) on the delivered clips of R7 R9 R10 (bf16 set here; FP8 set from readout_clips if its readings exist)
def indep_set(rdir, setname):
    ritems = jl(f"{rdir}/ind/items.jsonl"); rd = {"mind": {}, "malt": {}}
    for inst in rd:
        for f in glob.glob(f"{rdir}/ind/{inst}_*.jsonl"):
            for r in jl(f): rd[inst][r["video_id"]] = r
    KEY = {(it["arm"], it["task_id"]): it["video_id"] for it in ritems}; out = {}
    for inst in ("mind", "malt"):
        for row in ("R7", "R9", "R10"):
            rows = AG[(setname, row)]; p = np.zeros(76); cause = collections.Counter()
            for j, t in enumerate(ALL):
                b = rows[t]; hid = json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json")); prim = PRIMARY[hid["phenomenon"]]
                key = KEY.get((row, t))   # the delivered clip's reading key 'row::video_id'
                if not b["delivered"]: cause["not_delivered"] += 1; continue
                if key is None: cause["clip_missing"] += 1; continue
                rdg = rd[inst].get(key)
                if rdg is None or rdg.get("error"): cause["reading_missing_or_error"] += 1; continue
                q = rdg.get("quantities") or {}
                if not all((q.get(n) or {}).get("status") == "ok" for n in prim): cause["quantity_not_ok"] += 1; continue
                if not b.get("gate_pass"): cause["gate_fail"] += 1; continue
                ok = int(all(within(n, q[n]["value"], hid["key_quantities"][n]) for n in prim)); p[j] = ok; cause["pass" if ok else "out_of_tolerance"] += 1
            out[f"{row}|{inst}"] = {"vec": p, "causes": dict(cause)}
    return out
IND = {}
IND["bf16"] = indep_set(RO, "bf16")
if os.path.exists(f"{RO8}/ind/manifest.json"): IND["fp8"] = indep_set(RO8, "fp8")
res["indep"] = {s: {k: {"all76": cellsum(v["vec"], np.zeros(76), 0, I_ALL), "without_0024": cellsum(v["vec"], np.zeros(76), 0, I_NO24), "causes": v["causes"]} for k, v in d.items()} for s, d in IND.items()}
res["indep_contrast_R9_minus_R7"] = {s: {inst: cmp3(d[f"R9|{inst}"]["vec"], d[f"R7|{inst}"]["vec"]) for inst in ("mind", "malt")} for s, d in IND.items()}
json.dump(res, open(f"{OUT}/readout_bf16.json.tmp", "w"), indent=1, default=float); os.replace(f"{OUT}/readout_bf16.json.tmp", f"{OUT}/readout_bf16.json")
f = lambda c: f"{c['pass']*100:.1f} ({c['pass_k']:.1f}/{c['n']}) | unmeas {c['unmeas']*100:.1f} | calls {c['calls']:.2f}"
L = ["## Table 1 (all 76, fixed denominator)"] + [f"- {n}: {f(v['all76'])}  | C2-sel36 {v['c2sel36']['pass']*100:.1f} | t43hs40 {v['t43hs40']['pass']*100:.1f} | no-0024 {v['without_0024']['pass']*100:.1f}" for n, v in res["table_1_main"].items()]
for k in ("contrast_1_R9_minus_R7_bf16", "contrast_2_R9_minus_R8_bf16", "extra_R8_minus_R7_bf16"):
    L += [f"## {k}"] + [f"- {lab}: {c['diff']*100:+.1f} [{c['lo']*100:+.1f}, {c['hi']*100:+.1f}] n={c['tasks']}" for lab, c in res[k].items()]
L += ["## bf16 - fp8"] + [f"- {r} {lab}: {c['diff']*100:+.1f} [{c['lo']*100:+.1f}, {c['hi']*100:+.1f}]" for r, d in res["fp8_vs_bf16"].items() for lab, c in d["bf16_minus_fp8"].items()]
L += ["## Indep"] + [f"- {s} {k}: {v['all76']['pass']*100:.1f} ({v['all76']['pass_k']:.0f}/76) no-0024 {v['without_0024']['pass']*100:.1f}  causes {v['causes']}" for s, d in res["indep"].items() for k, v in d.items()]
open(f"{OUT}/readout_bf16.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
