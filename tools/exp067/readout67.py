#!/usr/bin/env python3
"""EXP-067 readout (spec 'readout rules', run after score067 scoring).  Same-task pairing, bootstrap 10,000 resamples of the 57 tasks, np.random.default_rng(0) (the same index matrix
idx = rng.integers(0, n, (10000, n)) for every comparison), 95% percentile interval; unmeasurable = fail.
Primary: A - S8 (S8 = harness.best_measured pick, D-284 add. 4), offline m0.1.4 pass-rate difference.  Secondary (reported, never replacing the primary): m-ind, both rulers, g0.1-gated
(clip passes the ruler AND its online gate g0.1 passed), b4 prefix (labelled 'prefix of the b8 run'), per phenomenon, measurable share, calls of A.  Descriptive rows: S8 spec-text pick, S8-first (s=0), S8-random (expected).
  python3 -I readout67.py --out_dir exp/results/EXP-067/readout   (paths are the fixed ones below)"""
import argparse, glob, json, os
import numpy as np

CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); REPO = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
W = f"{CK}/EXP-067/score_w"
E36 = f"{REPO}/exp/results/EXP-036/score/clips.jsonl"
NEW = f"{W}/main/readout/clips.jsonl"; A4 = f"{W}/a4/readout/clips.jsonl"
SEL = f"{CK}/EXP-067/reselect67_table.json"; B4 = f"{W}/b4picks.json"
A_EPS = f"{W}/a_eps/EXP-036/e36-olocked-b8r2/episodes"; S8_RUN = f"{CK}/EXP-067/e67-s8/episodes"
NB, SEED = 10000, 0


def rows(p):
    return {r["video_id"]: r for r in (json.loads(l) for l in open(p) if l.strip())}


def phen(t):
    e = t.split("-")[1] if t.startswith("MRW-") else t
    return "collision" if e.startswith("collision") else e


def ci(a, s, idx):
    d = (a[idx] - s[idx]).mean(axis=1)
    return {"diff": round(float((a - s).mean()), 4), "lo": round(float(np.percentile(d, 2.5)), 4), "hi": round(float(np.percentile(d, 97.5)), 4)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", required=True); a = ap.parse_args()
    old, new, a4 = rows(E36), rows(NEW), rows(A4) if os.path.exists(A4) else {}
    sel = {r["task_id"]: r for r in json.load(open(SEL))["rows"]}; b4 = json.load(open(B4))
    tasks = sorted(sel); n = len(tasks); assert n == 57
    def find(vid):                                              # scored row of an episode video id
        for k in (f"olocked--{vid}", f"simonly--{vid}", f"s8--{vid}", f"a4--{vid}"):
            for d in (old, new, a4):
                if k in d: return d[k]
        raise KeyError(vid)
    def gate_of(path, vid):
        return bool(((json.load(open(path))["videos"].get(vid) or {}).get("gate") or {}).get("pass"))
    T = {}
    for t in tasks:
        ol = next(r for r in old.values() if r["arm"] == "olocked" and r["task_id"] == t)
        s0 = next(r for r in old.values() if r["arm"] == "simonly" and r["task_id"] == t)
        aep = next(d for d in glob.glob(f"{A_EPS}/{t}-*"))
        s8ep = f"{S8_RUN}/{t}-e67_s8/state.json"
        s8h, s8s = find(sel[t]["harness_video"]), find(sel[t]["spec_video"])
        clips8 = [s0] + [r for r in new.values() if r["arm"] == "s8" and r["task_id"] == t]; assert len(clips8) == 8
        T[t] = {"A": ol, "S8": s8h, "SPEC": s8s, "FIRST": s0, "CL8": clips8, "A_pick4": find(b4[t]["A"]["pick"]) if b4[t]["A"]["pick"] else None, "S8_pick4": find(b4[t]["S8"]["pick"]),
                "A_gate": gate_of(aep + "/state.json", ol["src_vid"]), "S8_gate": gate_of(s8ep, sel[t]["harness_video"]), "A_calls": b4[t]["A"]["calls"],
                "A_b4_gate": gate_of(aep + "/state.json", b4[t]["A"]["pick"]) if b4[t]["A"]["pick"] else False, "S8_b4_gate": gate_of(s8ep, b4[t]["S8"]["pick"])}
    P = lambda key, ruler, g=False: np.array([float(T[t][key][ruler]["pass"] and (T[t][{"A": "A_gate", "S8": "S8_gate"}[key]] if g else True)) for t in tasks])
    both = lambda key: np.array([float(T[t][key]["m014"]["pass"] and T[t][key]["mind"]["pass"]) for t in tasks])
    idx = np.random.default_rng(SEED).integers(0, n, size=(NB, n))
    out = {"n_tasks": n, "bootstrap": {"resamples": NB, "rng": "np.random.default_rng(0).integers(0, n, (10000, n)) shared by every comparison", "interval": "95% percentile (2.5, 97.5)"}}
    out["primary_A_minus_S8_m014"] = {"A_pass": int(P("A", "m014").sum()), "S8_pass": int(P("S8", "m014").sum()), **ci(P("A", "m014"), P("S8", "m014"), idx)}
    out["secondary"] = {"m_ind": {"A_pass": int(P("A", "mind").sum()), "S8_pass": int(P("S8", "mind").sum()), **ci(P("A", "mind"), P("S8", "mind"), idx)},
                        "both_rulers": {"A_pass": int(both("A").sum()), "S8_pass": int(both("S8").sum()), **ci(both("A"), both("S8"), idx)}}
    gk = {}
    for ruler in ("m014", "mind"):
        gk[ruler] = {"A_pass_and_gate": int(P("A", ruler, True).sum()), "S8_pass_and_gate": int(P("S8", ruler, True).sum()), **ci(P("A", ruler, True), P("S8", ruler, True), idx)}
    gk["note"] = "description only: EXP-036 did not gate the selection; gate = online g0.1 of the delivered clip"; out["secondary"]["gated_g0.1"] = gk
    pb4 = lambda key, ruler: np.array([float(T[t][key][ruler]["pass"]) if T[t][key] else 0.0 for t in tasks])
    out["secondary"]["b4_prefix (prefix of the b8 run, not an independent b4 policy)"] = {
        r: {"A_pass": int(pb4("A_pick4", r).sum()), "S8_pass": int(pb4("S8_pick4", r).sum()), **ci(pb4("A_pick4", r), pb4("S8_pick4", r), idx)} for r in ("m014", "mind")}
    ph = {}
    for p in sorted({phen(t) for t in tasks}):
        ts = [i for i, t in enumerate(tasks) if phen(t) == p]
        ph[p] = {"tasks": len(ts), **{f"{r}_{k}": int(P(k, r)[ts].sum()) for r in ("m014", "mind") for k in ("A", "S8")}}
    out["secondary"]["by_phenomenon (description)"] = ph
    out["secondary"]["measurable_share"] = {k: {r: round(float(np.mean([T[t][k][r]["value"] is not None for t in tasks])), 3) for r in ("m014", "mind")} for k in ("A", "S8", "SPEC", "FIRST")}
    calls = [T[t]["A_calls"] for t in tasks]
    out["secondary"]["calls"] = {"A_mean": round(float(np.mean(calls)), 3), "A_distribution": {str(c): calls.count(c) for c in sorted(set(calls))}, "S8": 8}
    desc = {}
    for nm, key in (("S8 spec-text pick", "SPEC"), ("S8-first (s=0)", "FIRST")):
        desc[nm] = {r: {"pass": int(P(key, r).sum()), "A_minus": ci(P("A", r), P(key, r), idx)} for r in ("m014", "mind")}
    rnd = {r: np.array([np.mean([c[r]["pass"] for c in T[t]["CL8"]]) for t in tasks]) for r in ("m014", "mind")}
    desc["S8-random (expected over the 8 clips)"] = {r: {"pass": round(float(rnd[r].sum()), 3), "A_minus": ci(P("A", r), rnd[r], idx)} for r in ("m014", "mind")}
    out["descriptive_arms"] = desc
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(out, open(os.path.join(a.out_dir, "readout.json"), "w"), indent=1)
    with open(os.path.join(a.out_dir, "per_task_A_S8.jsonl"), "w") as f:
        for t in tasks:
            f.write(json.dumps({"task_id": t, "phenomenon": phen(t), "A_video": T[t]["A"]["src_vid"], "S8_video": sel[t]["harness_video"], "S8_s": sel[t].get("harness_s"),
                                "A_m014_pass": T[t]["A"]["m014"]["pass"], "S8_m014_pass": T[t]["S8"]["m014"]["pass"], "A_mind_pass": T[t]["A"]["mind"]["pass"], "S8_mind_pass": T[t]["S8"]["mind"]["pass"],
                                "A_m014_value": T[t]["A"]["m014"]["value"], "S8_m014_value": T[t]["S8"]["m014"]["value"], "request": T[t]["A"]["request"], "quantity": T[t]["A"]["quantity"],
                                "A_gate_g01": T[t]["A_gate"], "S8_gate_g01": T[t]["S8_gate"], "A_calls": T[t]["A_calls"], "S8_calls": 8,
                                "A_b4_video": b4[t]["A"]["pick"], "S8_b4_video": b4[t]["S8"]["pick"], "A_b4_m014_pass": T[t]["A_pick4"]["m014"]["pass"] if T[t]["A_pick4"] else False,
                                "S8_b4_m014_pass": T[t]["S8_pick4"]["m014"]["pass"], "SPEC_m014_pass": T[t]["SPEC"]["m014"]["pass"], "FIRST_m014_pass": T[t]["FIRST"]["m014"]["pass"]}) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
