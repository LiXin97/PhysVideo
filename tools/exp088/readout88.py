#!/usr/bin/env python3
""" 11-05 EXP-088 readout (spec section 4, written before any R1 number). Inputs per split: CK/EXP-088/<split>/{plan.jsonl,picks.json,estage/per_clip.jsonl} (final, after D-383 exclusions) and the
EXP-083b per-clip rows (exp/results/EXP-083/per_clip_m014.jsonl) for S_best8_m / Simulation-only / Reconciliation (delivered).
pass_e per task = follow_e verdict 'follows' AND g0.1 gate pass of the PICKED clip (083b convention); no pick / undelivered / unreadable = fail; denominator fixed (300 / 300 / 76).
Paired bootstrap over tasks, 10,000 draws, default_rng(0), 95% percentile. MAIN: (Recon+pick) - S_best8_m, test300. SECONDARY: same on Unseen 300; (Recon+pick) - Simulation-only on test300 and Unseen 300.
DESCRIPTIVE: hard76 (Recon+pick) - Simulation-only; (Recon+pick) - Recon (delivered); new renders per task; pick source (original c_i / new); same difference under m0.1.4 gated pass; D-383 table.
usage: python3 readout88.py [--out exp/results/EXP-088]"""
import argparse, collections, json, os, numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = (os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-088")
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{PV}/exp/results/EXP-088"); ap.add_argument("--estage", default="estage"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
PC = jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl")
CMP = {"test300": {"S_best8_m": "+measurement selection (Sim-only pool)", "Sim-only": "Simulation-only", "Recon": "Reconciliation (locked)"},
       "unseen300": {"S_best8_m": "+measurement selection (Unseen)", "Sim-only": "Simulation-only (Unseen)", "Recon": "Reconciliation (Unseen)"},
       "hard76": {"Sim-only": "Simulation-only (Hard76, 397B FP8)", "Recon": "Reconciliation (Hard76, 397B FP8)"}}
def cmp_vec(split, key, T, fn):
    g = collections.defaultdict(list)
    for r in PC:
        if r["split"] == split and r["row"] == CMP[split][key] and r["video"]: g[r["task"]].append(fn(r))
    return np.array([float(np.mean(g[t])) if t in g else 0.0 for t in T])
rng = np.random.default_rng(0)
def boot(x, y, B=10000):
    d = x - y; n = len(d); s = d[rng.integers(0, n, (B, n))].mean(1)
    return {"mine": float(x.mean()), "other": float(y.mean()), "diff": float(d.mean()), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5)), "n_tasks": int(n),
            "mine_only": int(((x == 1) & (y == 0)).sum()), "other_only": int(((x == 0) & (y == 1)).sum())}
R = {"spec": "exp/queue/EXP-088.md section 4; D-383", "bootstrap": {"n": 10000, "seed": 0, "ci": "95% percentile, paired by task"}, "splits": {}, "pairs": []}; V = {}
for sp in ("test300", "unseen300", "hard76"):
    plan = {json.loads(l)["task"]: json.loads(l) for l in open(f"{CK}/{sp}/plan.jsonl")}; T = sorted(plan); picks = json.load(open(f"{CK}/{sp}/picks.json")); pc = {r["task"]: r for r in jl(f"{CK}/{sp}/{a.estage}/per_clip.jsonl")}
    pe = np.zeros(len(T)); pm = np.zeros(len(T)); cat = collections.Counter(); src = collections.Counter(); newn = []
    for i, t in enumerate(T):
        pk = picks.get(t) or {}; r = pc.get(t); p = plan[t]
        newn.append(p["n_new"])
        if not pk.get("pick"): cat["not_delivered"] += 1; continue
        src["delivered original" if pk["is_delivered"] else ("other original" if pk["src"] == "orig" else "new render")] += 1
        cat[(r or {}).get("category", "no_row")] += 1
        pe[i] = float(bool(r and r.get("category") == "follows" and pk.get("gate"))); pm[i] = float(bool(pk.get("pass_m014_gated")))
    V[sp] = {"T": T, "pe": pe, "pm": pm}
    R["splits"][sp] = {"tasks": len(T), "pass_e_gated": float(pe.mean()), "pass_m014_gated": float(pm.mean()), "categories": dict(cat), "pick_source": dict(src),
                       "new_renders_per_task": {"mean": float(np.mean(newn)), "total": int(sum(newn)), "dist": dict(collections.Counter(newn))},
                       "d383": {"tasks_with_exclusion": sum(1 for t in T if (picks.get(t) or {}).get("excluded")), "clips_excluded": sum(len((picks.get(t) or {}).get("excluded", [])) for t in T)}}
def pair(name, sp, key, tag):
    T = V[sp]["T"]; o = cmp_vec(sp, key, T, lambda r: float(r["pass_e"])); b = boot(V[sp]["pe"], o); om = cmp_vec(sp, key, T, lambda r: float(bool(r["m014_pass"]))); bm = boot(V[sp]["pm"], om)
    R["pairs"].append({"name": name, "role": tag, "split": sp, "pass_e": b, "m014_gated_pass": bm})
pair("Recon+pick - S_best8_m", "test300", "S_best8_m", "MAIN"); pair("Recon+pick - S_best8_m", "unseen300", "S_best8_m", "secondary")
pair("Recon+pick - Sim-only", "test300", "Sim-only", "secondary"); pair("Recon+pick - Sim-only", "unseen300", "Sim-only", "secondary")
pair("Recon+pick - Sim-only", "hard76", "Sim-only", "descriptive"); pair("Recon+pick - Recon (delivered)", "test300", "Recon", "descriptive"); pair("Recon+pick - Recon (delivered)", "unseen300", "Recon", "descriptive"); pair("Recon+pick - Recon (delivered)", "hard76", "Recon", "descriptive")
json.dump(R, open(a.out + "/readout.json.tmp", "w"), indent=1); os.replace(a.out + "/readout.json.tmp", a.out + "/readout.json")
L = ["# EXP-088 readout (R1: Reconciliation + re-seeded renders, pick by S_best8_m rule)", "", "e = follow_e 'follows' AND g0.1 pass of the picked clip; fixed denominator; paired task bootstrap 10,000, default_rng(0), 95% percentile. Read the spec for roles (MAIN / secondary / descriptive).", "",
     "| pair | split | role | mine | other | diff | 95% CI | mine-only / other-only | m0.1.4 gated diff |", "|---|---|---|---|---|---|---|---|---|"]
for p in R["pairs"]:
    e = p["pass_e"]; m = p["m014_gated_pass"]
    L.append(f"| {p['name']} | {p['split']} | {p['role']} | {e['mine']:.3f} | {e['other']:.3f} | {e['diff']:+.3f} | [{e['lo']:+.3f}, {e['hi']:+.3f}] | {e['mine_only']} / {e['other_only']} | {m['diff']:+.3f} [{m['lo']:+.3f}, {m['hi']:+.3f}] |")
L += ["", "## Per split", ""]
for sp, d in R["splits"].items():
    L += [f"### {sp}", f"- tasks {d['tasks']}; pass_e (gated) {d['pass_e_gated']:.3f}; m0.1.4 gated pass {d['pass_m014_gated']:.3f}", f"- categories of the picked clips: {d['categories']}", f"- pick source: {d['pick_source']}",
          f"- new renders per task: mean {d['new_renders_per_task']['mean']:.2f}, total {d['new_renders_per_task']['total']}, distribution {d['new_renders_per_task']['dist']}", f"- D-383 (lost original clip, re-render failed / sha mismatch): tasks hit {d['d383']['tasks_with_exclusion']}, clips excluded {d['d383']['clips_excluded']}", ""]
open(a.out + "/readout.md.tmp", "w").write("\n".join(L) + "\n"); os.replace(a.out + "/readout.md.tmp", a.out + "/readout.md"); print("\n".join(L[:14]))
