#!/usr/bin/env python3
"""Generate fig:s-passk panel (b) data and the supp. numbers for EXP-045 R2 (D-318, 11-03): the fine-tuned 27B
start (sft27_v0) and the policy after two rounds of measurement-filtered online RFT (R2, training seeds 0-2) on the 40 sealed
two-ball pendulum-collision tasks (t43hs). Same setting as panel (a): temperature 1, 4-step renderer, b = 8 per episode.

Input: exp/results/EXP-045/r2/labels_H/rollouts.jsonl (readout; 3,840 rows: run e45-H-r2_s{0,1,2}-j{0..15}
and e45-H-sft27_v0-j{0..47}; sha256 checked below), exp/results/EXP-045/r2/r2_readout.json (registered intervals),
exp/results/EXP-045/t43hs_tasks.txt (task order).
- pass = F_meas (m0.1.4; undelivered or unmeasurable = fail); program correct = F_sim (delivered, gate passed, the program's
  simulation within tolerance), both over all episodes.
- pass@k: unbiased estimator 1 - C(n-c, k) / C(n, k) per task, averaged over tasks (as make_passk.py), per training seed.
- registered interval (D-318): task bootstrap with checkpoints and sampling columns fixed, from r2_readout.json.
- joint interval (D-318 add. 1 (2)): tasks + shared sampling columns j + training seeds resampled together, 10,000 draws,
 numpy default_rng(0); same draw order as the authors' readouts/readouts/e045r2/joint_boot.py, checked
  against its output [+0.3161, +0.4698].
Writes paper/figures/gen/passk_r2_data.tex (\\PKH... macros). Usage: python3 paper/tools/make_passk_r2.py
"""
import json, os, re, math, hashlib, collections
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
E = os.path.join(ROOT, "exp/results/EXP-045")
ROLL = os.path.join(E, "r2/labels_H/rollouts.jsonl")
OUT = os.path.join(ROOT, "paper/figures/gen/passk_r2_data.tex")
pct = lambda x: str((Decimal(repr(float(x))) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP))
pts = lambda x: str((Decimal(repr(float(x))) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP))

assert hashlib.sha256(open(ROLL, "rb").read()).hexdigest().startswith("da68ace53c36aac0"), "rollouts.jsonl changed"
H = [l.strip().rsplit("/", 1)[-1].removesuffix(".json") for l in open(os.path.join(E, "t43hs_tasks.txt")) if l.strip()]
assert len(H) == 40
cells = collections.defaultdict(dict)
for l in open(ROLL):
    r = json.loads(l); m = re.match(r"(.+)-j(\d+)$", r["run"])
    cells[m.group(1)][(r["task_id"], int(m.group(2)))] = (str(r["F_meas"]) == "True", str(r["F_sim"]) == "True", bool(r["delivered"]))
SEEDS = ["e45-H-r2_s0", "e45-H-r2_s1", "e45-H-r2_s2"]; V0 = "e45-H-sft27_v0"
NJ = {**{s: 16 for s in SEEDS}, V0: 48}
assert {m: len(c) for m, c in cells.items()} == {m: 40 * n for m, n in NJ.items()}, {m: len(c) for m, c in cells.items()}
X = {m: np.array([[cells[m][(t, j)][0] for j in range(n)] for t in H], float) for m, n in NJ.items()}
S = {m: np.array([[cells[m][(t, j)][1] for j in range(n)] for t in H], float) for m, n in NJ.items()}
D = {m: np.array([[cells[m][(t, j)][2] for j in range(n)] for t in H], float) for m, n in NJ.items()}

ro = json.load(open(os.path.join(E, "r2/r2_readout.json")))
pR = np.mean([X[s].mean() for s in SEEDS]); pV = X[V0].mean()
assert abs(pR - ro["main_F_meas"]["p_R2"]) < 5e-6 and abs(pV - ro["main_F_meas"]["p_v0"]) < 5e-6, (pR, pV)
sR = np.mean([S[s].mean() for s in SEEDS]); sV = S[V0].mean()
assert abs(sR - ro["cond2_F_sim"]["p_R2"]) < 5e-6 and abs(sV - ro["cond2_F_sim"]["p_v0"]) < 5e-6, (sR, sV)
reg = ro["main_F_meas"]["d"]

# joint bootstrap (same draw order as joint_boot.py)
d0 = np.mean([X[s].mean(1) for s in SEEDS], 0) - X[V0].mean(1)
rng = np.random.default_rng(0); out = []
for _ in range(10000):
    ti = rng.integers(0, 40, 40); jr = rng.integers(0, 16, 16); jv = rng.integers(0, 48, 48); si = rng.integers(0, 3, 3)
    v0 = X[V0][ti][:, jv].mean(1)
    b = np.mean([X[SEEDS[k]][ti][:, jr].mean(1) for k in si], 0)
    out.append((b - v0).mean())
jlo, jhi = np.percentile(out, 2.5), np.percentile(out, 97.5)
assert (round(float(jlo), 4), round(float(jhi), 4)) == (0.3161, 0.4698), (jlo, jhi)

def passk(n, c, k): return 1.0 - (math.comb(n - c, k) / math.comb(n, k) if n - c >= k else 0.0)
def curve(m, ks): return {k: float(np.mean([passk(NJ[m], int(c), k) for c in X[m].sum(1)])) for k in ks}
cs = {s: curve(s, [1, 2, 4, 8, 16]) for s in SEEDS}; cv = curve(V0, [1, 2, 4, 8, 16, 32, 48])
assert [round(cs[s][1], 3) for s in SEEDS] == [0.414, 0.406, 0.402] and all(cs[s][16] == 1.0 for s in SEEDS), cs
assert (round(cv[1], 3), round(cv[4], 3), round(cv[16], 3)) == (0.015, 0.056, 0.187), cv
assert all(cs[s][k] >= cv[k] for s in SEEDS for k in cs[s]), "a seed below the start"
solvedV = int((X[V0].sum(1) > 0).sum()); assert solvedV == 16 and all(int((X[s].sum(1) > 0).sum()) == 40 for s in SEEDS)
# descriptive (D-318 add. 1 (3)): pass rate among delivered episodes; delivery rate
delR = sum(X[s][D[s] == 1].sum() for s in SEEDS) / sum(D[s].sum() for s in SEEDS); delV = X[V0][D[V0] == 1].sum() / D[V0].sum()
dlvR = np.mean([D[s].mean() for s in SEEDS]); dlvV = D[V0].mean()
assert (round(delR, 3), round(delV, 3), round(dlvR, 3), round(dlvV, 3)) == (0.586, 0.047, 0.695, 0.307), (delR, delV, dlvR, dlvV)

co = lambda c: " ".join("(%d,%s)" % (k, pct(v)) for k, v in c.items())
L = ["% GENERATED by paper/tools/make_passk_r2.py from exp/results/EXP-045/r2/labels_H/rollouts.jsonl (sha256 da68ace53c36aac0)"
     " and r2/r2_readout.json. Do not edit."]
L += ["\\gdef\\PKHv{%s}" % co(cv)] + ["\\gdef\\PKHs%s{%s}" % ("ABC"[i], co(cs[s])) for i, s in enumerate(SEEDS)]
M = {"N": "40", "vOne": pct(cv[1]), "vSixteen": pct(cv[16]), "vSolved": str(solvedV), "rOne": pct(pR),
     "sAOne": pct(cs[SEEDS[0]][1]), "sBOne": pct(cs[SEEDS[1]][1]), "sCOne": pct(cs[SEEDS[2]][1]),
     "d": pts(reg["mean"]), "dLo": pts(reg["lo"]), "dHi": pts(reg["hi"]), "jLo": pts(jlo), "jHi": pts(jhi),
     "simR": pct(sR), "simV": pct(sV), "delR": pct(delR), "delV": pct(delV), "dlvR": pct(dlvR), "dlvV": pct(dlvV)}
L += ["\\gdef\\PKH%s{%s}" % (k, v) for k, v in M.items()]
s = "\n".join(L) + "\n"
open(OUT + ".tmp", "w").write(s); os.replace(OUT + ".tmp", OUT); print(s)
