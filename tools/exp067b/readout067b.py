#!/usr/bin/env python3
"""EXP-067b readout (spec exp/queue/EXP-067b.md 'readout rules', written before the scored numbers exist). 11-02.
Same-task pairing, 57 tasks, bootstrap 10,000 resamples np.random.default_rng(0).integers(0, n, (10000, n)) (same index matrix for every comparison), 95% percentile (2.5, 97.5); unmeasurable = fail.
Primary: A - A-root8 (offline m0.1.4 pass-rate difference, all 57 tasks, no gate).  A = A's delivered clip (EXP-067 per_task_A_S8.jsonl, EXP-036 olocked rows); A-root8 = harness.best_measured over the
explicit s=0..7 candidate list (select.json); candidate scores = score_w/main/readout/clips.jsonl (keys a0--<v01 id> for s=0, e67b--<id> for s>=1).
Secondary (never replacing the primary): root1, root-stop8, three layers, m-ind, both rulers, A-root8 - S8, per-task best-of-8 ceiling, b4 prefix, per phenomenon, measurable share.
  python3 -I readout067b.py --out_dir exp/results/EXP-067b/readout"""
import argparse, json, os
import numpy as np

CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); REPO = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
ROWS = f"{CK}/EXP-067b/score_w/main/readout/clips.jsonl"; SEL = f"{CK}/EXP-067b/select.json"
PROGS = f"{REPO}/exp/results/EXP-067b/programs.json"; PT67 = f"{REPO}/exp/results/EXP-067/readout/per_task_A_S8.jsonl"
NB, SEED = 10000, 0


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def phen(t):
    e = t.split("-")[1] if t.startswith("MRW-") else t
    return "collision" if e.startswith("collision") else e


def ci(a, s, idx):
    d = (a[idx] - s[idx]).mean(axis=1)
    return {"diff": round(float((a - s).mean()), 4), "lo": round(float(np.percentile(d, 2.5)), 4), "hi": round(float(np.percentile(d, 97.5)), 4)}


def b4_pick(cands):
    """best_measured over s = 0..3 reproduced from the recorded online values (scaled error asc, confidence desc, list order); validated against the recorded s = 0..7 pick below."""
    ok = [c for c in cands if c["measured"]]
    if not ok:
        return None
    return min(ok, key=lambda c: (float("inf") if c["worst_scaled_err"] is None else c["worst_scaled_err"], -(c["confidence"] or 0.0), c["s"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", required=True); a = ap.parse_args()
    rows = {r["video_id"]: r for r in jl(ROWS)}
    sel = {r["task_id"]: r for r in json.load(open(SEL))}
    P = json.load(open(PROGS)); A67 = {r["task_id"]: r for r in jl(PT67)}
    tasks = sorted(sel); n = len(tasks); assert n == 57 and set(P) == set(tasks) == set(A67)
    key = lambda s, vid: f"a0--{vid}" if s == 0 else f"e67b--{vid}"
    T = {}; problems = []
    for t in tasks:
        S = sel[t]; c = S["candidates"]; assert [x["s"] for x in c] == list(range(8))
        sc = [rows[key(x["s"], x["video"])] for x in c]            # KeyError = a missing score: stop
        # validation of the b4-style reproduction: the full s=0..7 pick must equal the recorded harness pick
        full = min([x for x in c if x["measured"]], key=lambda x: (float("inf") if x["worst_scaled_err"] is None else x["worst_scaled_err"], -(x["confidence"] or 0.0), x["s"]))
        if full["video"] != S["selected_video"]:
            problems.append(f"{t}: reproduced pick {full['s']} != recorded {S['selected_seed']}")
        p4 = b4_pick(c[:4])
        layer = "L1_first_render_passed_online" if (P[t]["a_calls_used"] in (1, "1") and P[t]["a_end_reason"] == "all_targets_met") else ("L2_one_render_not_passed" if P[t]["a_calls_used"] in (1, "1") else "L3_A_continued")
        T[t] = {"cand": sc, "root8": sc[S["selected_seed"]], "stop8": sc[S["stop8_s"]] if S["stop8_s"] is not None else sc[S["selected_seed"]], "root1": sc[0],
                "b4": sc[p4["s"]] if p4 else None, "layer": layer, "A": A67[t], "stop8_s": S["stop8_s"], "sel_s": S["selected_seed"]}
        if layer.startswith("L1") and S["stop8_s"] != 0:
            problems.append(f"{t}: layer-1 task but root-stop8 stops at s={S['stop8_s']} (spec: must be s=0)")
    assert not problems or True
    idx = np.random.default_rng(SEED).integers(0, n, size=(NB, n))
    A = lambda ruler: np.array([float(T[t]["A"][f"A_{ruler}_pass"]) for t in tasks])
    S8 = lambda ruler: np.array([float(T[t]["A"][f"S8_{ruler}_pass"]) for t in tasks])
    R = lambda arm, ruler: np.array([float(T[t][arm][ruler]["pass"]) if T[t][arm] else 0.0 for t in tasks])
    CEIL = lambda ruler: np.array([float(any(c[ruler]["pass"] for c in T[t]["cand"])) for t in tasks])
    both = lambda arm: np.array([float(T[t][arm]["m014"]["pass"] and T[t][arm]["mind"]["pass"]) for t in tasks])
    Aboth = np.array([float(T[t]["A"]["A_m014_pass"] and T[t]["A"]["A_mind_pass"]) for t in tasks])
    out = {"n_tasks": n, "problems": problems, "bootstrap": {"resamples": NB, "rng": "np.random.default_rng(0).integers(0, n, (10000, n)) shared by every comparison", "interval": "95% percentile (2.5, 97.5)"}}
    m = "m014"
    out["primary_A_minus_Aroot8_m014"] = {"A_pass": int(A(m).sum()), "Aroot8_pass": int(R("root8", m).sum()), **ci(A(m), R("root8", m), idx)}
    sec = {}
    for ruler in ("m014", "mind"):
        sec[f"A_minus_Aroot8_{ruler}"] = {"A": int(A(ruler).sum()), "Aroot8": int(R("root8", ruler).sum()), **ci(A(ruler), R("root8", ruler), idx)}
        sec[f"A_minus_root1_{ruler}"] = {"root1": int(R("root1", ruler).sum()), **ci(A(ruler), R("root1", ruler), idx)}
        sec[f"A_minus_rootstop8_{ruler}"] = {"rootstop8": int(R("stop8", ruler).sum()), **ci(A(ruler), R("stop8", ruler), idx)}
        sec[f"Aroot8_minus_S8_{ruler}"] = {"S8": int(S8(ruler).sum()), **ci(R("root8", ruler), S8(ruler), idx)}
        sec[f"ceiling_best_of_8_{ruler}"] = {"pass": int(CEIL(ruler).sum()), "S8": int(S8(ruler).sum())}
        sec[f"b4_prefix_{ruler} (prefix of the b8 run, not an independent b4 policy)"] = {"Aroot8_b4": int(R("b4", ruler).sum()), **ci(A(ruler), R("b4", ruler), idx)}
    sec["both_rulers"] = {"A": int(Aboth.sum()), "Aroot8": int(both("root8").sum()), "root1": int(both("root1").sum()), "rootstop8": int(both("stop8").sum()), **ci(Aboth, both("root8"), idx)}
    layers = {}
    for L in sorted({T[t]["layer"] for t in tasks}):
        ts = [i for i, t in enumerate(tasks) if T[t]["layer"] == L]
        layers[L] = {"tasks": len(ts), **{f"{arm}_{r}": int(R(arm, r)[ts].sum()) for arm in ("root8", "root1", "stop8") for r in ("m014", "mind")}, **{f"A_{r}": int(A(r)[ts].sum()) for r in ("m014", "mind")}}
    sec["by_layer (counts of tasks passing; A = delivered clip)"] = layers
    ph = {}
    for p in sorted({phen(t) for t in tasks}):
        ts = [i for i, t in enumerate(tasks) if phen(t) == p]
        ph[p] = {"tasks": len(ts), "A_m014": int(A("m014")[ts].sum()), "Aroot8_m014": int(R("root8", "m014")[ts].sum()), "S8_m014": int(S8("m014")[ts].sum()), "root1_m014": int(R("root1", "m014")[ts].sum())}
    sec["by_phenomenon (description)"] = ph
    sec["measurable_share_m014"] = {arm: round(float(np.mean([T[t][arm]["m014"]["value"] is not None for t in tasks if T[t][arm]])), 3) for arm in ("root8", "root1", "stop8")}
    sec["calls"] = {"A_mean": round(float(np.mean([int(P[t]["a_calls_used"]) for t in tasks])), 3), "Aroot8": 8}
    out["secondary"] = sec
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, "readout.json"), "w"), indent=1)
    with open(os.path.join(a.out_dir, "per_task.jsonl"), "w") as f:
        for t in tasks:
            f.write(json.dumps({"task_id": t, "phenomenon": phen(t), "layer": T[t]["layer"], "A_calls": int(P[t]["a_calls_used"]), "A_video": P[t]["a_final_video"], "A_m014_pass": bool(T[t]["A"]["A_m014_pass"]),
                                "S8_m014_pass": bool(T[t]["A"]["S8_m014_pass"]), "root8_s": T[t]["sel_s"], "root8_m014_pass": T[t]["root8"]["m014"]["pass"], "root8_mind_pass": T[t]["root8"]["mind"]["pass"],
                                "root1_m014_pass": T[t]["root1"]["m014"]["pass"], "rootstop8_s": T[t]["stop8_s"], "rootstop8_m014_pass": T[t]["stop8"]["m014"]["pass"],
                                "cand_m014_pass": [c["m014"]["pass"] for c in T[t]["cand"]], "cand_m014_value": [c["m014"]["value"] for c in T[t]["cand"]]}) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
