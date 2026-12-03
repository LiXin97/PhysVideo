#!/usr/bin/env python3
"""[hard200 e3 10-31,: arms vlm_E, meas259, meas_E merged (original non-affected + clean rerun affected); delivered clip = the episode scores.jsonl names; hidden t19b; items tools/exp031e/e31e_items_hard200_e3.py, rulers in CK/EXP-031e/rulers3.] EXP-031e test-low readout on the m-alt-v2 ruler (10-28; numbers only; 10-27: m-alt-v2 on the delivered test-low clips of 7 arms, 031b convention of
tools/exp031b/e31b_readout.py ruler()): pass = every PRIMARY quantity status ok AND within the hidden tolerance (data/physspec/v1/hidden/t19b) AND the g0.1 gate of the delivered clip (bill.gate.pass);
not delivered = fail; unmeasurable / gate fail = fail; clip lost with a reclaimed node (delivered, in no sync tar; CK/EXP-031e/rulers/missing.json) = 'missing': main = the task is dropped from the pair
(only pairs that involve that arm), also reported: missing = not passed (200 denominator) and missing = passed. The delivered clip = bill.final.video_id of the earliest episode of the task (as the items builder).
Pairs as tools/exp031e/e31e_testlow_readout.py, each all / C3 / P5; m0.1.4 on the same task sets alongside. Pairing / bootstrap = tools/exp004/e4e_readout.py (task-paired, 10,000, seed 0, 95 % percentile).
Writes exp/results/EXP-031e/hard200_readout_malt_e3.json. usage: python tools/exp031e/e31e_testlow_readout_malt.py"""
import collections, glob, importlib.util, json, subprocess, sys
REPO = __import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = __import__("os").environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); EP = f"{CK}/EXP-004"; RUL = f"{CK}/EXP-031e/rulers3"
sys.path.insert(0, f"{REPO}")
spec = importlib.util.spec_from_file_location("e8e2_readout", f"{REPO}/tools/exp008e/e8e2_readout.py")
E2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(E2)
E4E = E2.E4E
assert E4E.N_BOOT == 10000 and E4E.SEED == 0
from srm.consts import PRIMARY  # noqa: E402
from srm.tolerance import within  # noqa: E402
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]  # noqa: E731
T = E4E.task_list(E2.TASKS); assert len(T) == 200
jl2 = lambda p: [json.loads(l) for l in open(p) if l.strip()]  # noqa: E731
AFF = set(json.load(open(f"{CK}/EXP-031e/clean/affected_tasks_meas.json")))
def rows_of(run, ts):
    return {r["task_id"]: r["episode_id"] for r in jl2(f"{EP}/{run}/scores.jsonl") if r["task_id"] in ts}
SEL = {"vlm_E": [("e31e-hard200-rft31e_vlm_hard_E", rows_of("e31e-hard200-rft31e_vlm_hard_E", set(T)))],
       "meas259": [("e31e-hard200-rft31e_meas259_hard_E", rows_of("e31e-hard200-rft31e_meas259_hard_E", set(T)))],
       "meas_E": [("e31e-hard200-rft31e_meas_hard_E", rows_of("e31e-hard200-rft31e_meas_hard_E", set(T) - AFF)), ("e31e-clean-rft31e_meas_hard_E", rows_of("e31e-clean-rft31e_meas_hard_E", AFF))]}
RUNS = {k: [r for r, _ in v] for k, v in SEL.items()}
PAIRS = [("meas259", "vlm_E"), ("meas259", "meas_E"), ("meas_E", "vlm_E")]
L = {k: E4E.load_arm([(f"{EP}/{r}", set(m.values())) for r, m in v], T) for k, v in SEL.items()}
miss = json.load(open(f"{RUL}/missing.json"))["missing"]
rows = {r["video_id"]: r for f in sorted(glob.glob(f"{RUL}/malt_[0-9]*.jsonl")) for r in jl(f)}
hidden = {t: json.load(open(f"{REPO}/data/physspec/v1/hidden/t19b/{t}.json")) for t in T}
BILL = {k: {tt: json.load(open(f"{EP}/{r}/episodes/{eid}/bill.json")) for r, m in v for tt, eid in m.items()} for k, v in SEL.items()}
for k in BILL: assert set(BILL[k]) == set(T), k


def ruler(arm):
    out = {}
    for t in T:
        e = BILL[arm].get(t)
        if e is None or not e.get("final"):
            out[t] = ("fail", "no_clip"); continue
        if t in miss[arm]:
            out[t] = ("missing", "missing_clip"); continue
        r = rows.get(f"{arm}::{e['final']['video_id']}")
        prim = PRIMARY[hidden[t]["phenomenon"]]
        if r is None:
            out[t] = ("missing", "no_reading"); continue
        q = r.get("quantities") or {}
        if r.get("error") or not all((q.get(n) or {}).get("status") == "ok" for n in prim):
            out[t] = ("fail", "measure_fail"); continue
        if not (e.get("gate") or {}).get("pass"):
            out[t] = ("fail", "gate_fail"); continue
        out[t] = ("pass" if all(within(n, q[n]["value"], hidden[t]["key_quantities"][n]) for n in prim) else "fail", "measured")
    return out


def diff_stats(pa, pb, TT):
    d = [int(pa[t]) - int(pb[t]) for t in TT]; n = len(TT); net = sum(d)
    return {"n": n, "pass_arm": sum(int(pa[t]) for t in TT), "pass_base": sum(int(pb[t]) for t in TT), "net": net, "diff": round(net / n, 4) if n else None, "diff_exact": f"{net}/{n}",
            "ci95": E4E.boot_ci(d) if n else None}


R = {k: ruler(k) for k in RUNS}
val = lambda k, t, m: (R[k][t][0] == "pass") if R[k][t][0] != "missing" else m  # noqa: E731
res = {"label": "EXP-031e hard200 m-alt-v2 readout (numbers only)", "runs": RUNS, "readings": len(rows), "malt_code": sorted({r.get("malt_code") for r in rows.values()}),
       "arms": {k: {"pass_malt": sum(1 for t in T if R[k][t][0] == "pass"), "fail": sum(1 for t in T if R[k][t][0] == "fail"), "missing": sum(1 for t in T if R[k][t][0] == "missing"),
                    "classes": dict(collections.Counter(c for _, c in R[k].values())), "pass_m014": L[k]["n_pass"]} for k in RUNS},
       "missing_tasks": miss, "paired": {}}
for a, b in PAIRS:
    out = {}
    for pref in (None, "C3", "P5"):
        S = [t for t in T if pref is None or t.startswith(pref + "-")]
        ok = [t for t in S if R[a][t][0] != "missing" and R[b][t][0] != "missing"]
        sets = {"main_pair_dropped": (ok, False, False), "missing_all_fail": (S, False, False), "missing_all_pass": (S, True, True)}
        o = {nm: diff_stats({t: val(a, t, ma) for t in TT}, {t: val(b, t, mb) for t in TT}, TT) for nm, (TT, ma, mb) in sets.items()}
        o["m014_same_tasks"] = diff_stats(L[a]["pass"], L[b]["pass"], ok)
        out[pref or "all"] = o
    res["paired"][f"{a} - {b}"] = out
res["repo_head"] = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
E2.atomic(f"{REPO}/exp/results/EXP-031e/hard200_readout_malt_e3.json", json.dumps(res, indent=1, default=str) + "\n")
print(json.dumps(res["arms"], default=str))
for k, v in res["paired"].items():
    print(k, {p: {nm: (x["n"], x["pass_arm"], x["pass_base"], x["diff"], x["ci95"]) for nm, x in o.items() if nm != "missing_all_pass"} for p, o in v.items()})
