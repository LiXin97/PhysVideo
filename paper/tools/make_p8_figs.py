#!/usr/bin/env python3
"""Data of the two page-8 result figures (request of 11-05; numbers checked by the authors).
Usage: make_p8_figs.py <output .tex>  (figures/gen/p8_data.tex of the target tree). Every value is read from its result file or
asserted against the number that the paper already prints; no new runs."""
import json, os, re, sys
ROOT = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
OUT = sys.argv[1]
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
j = lambda p: json.load(open(os.path.join(ROOT, p)))
pct = lambda k, n: 100.0 * k / n
M = {}

# Fig. A (a): Unseen, 240 single-event tasks. T2V = best of 8 picked by the VLM judge (D-358).
s86 = j("readouts/exp086/score86.json")["per_task"]
assert len(s86) == 240
t2v_ind, rec_ind = sum(v["t2v"][1] for v in s86.values()), sum(v["recon"][1] for v in s86.values())
assert (t2v_ind, rec_ind) == (5, 148)
R = j("exp/results/EXP-052/readout_052.json")["per_task_pass"]
idx = [i for i, t in enumerate(R["order"]) if not t.startswith("C3")]
assert len(idx) == 240
rec_our = sum(bool(R["A_locked"][i]) for i in idx)
print("Unseen 240, our measurer: reconciliation", rec_our, "/ 240 =", round(pct(rec_our, 240), 2))
assert rec_our == 210  # 87.5
# T2V under our measurer: 5 / 240, recomputed 11-05 from the picks of exp/results/EXP-086/sample.jsonl with CK/EXP-052/t2v/pool_scores/{meas,gate}_*.jsonl and the hidden tolerances (D-394 (c); supp. Tab. S14 prints 87.5 against 2.1)
M.update(AaTo=pct(5, 240), AaRo=pct(rec_our, 240), AaTi=pct(t2v_ind, 240), AaRi=pct(rec_ind, 240))

# Fig. A (b): 76 hard tasks, bf16; 100 further sealed hard tasks, FP8.
H = j("paper/tables/gen/hard76_paper.json")
T = j("readouts/tab4/tab4_e_TAprime.json")
h = T["group_397B"]["hard76"]
rb = open(os.path.join(ROOT, "exp/results/EXP-061/readout_20261105/readout_bf16.md")).read()
assert "bf16 R7|malt: 21.1 (16/76)" in rb and "bf16 R9|malt: 59.2 (45/76)" in rb
M.update(AbSo=float(H["sim"]), AbRo=float(H["rec"]), AbSs=pct(16, 76), AbRs=pct(45, 76), AbSv=h["sim_only_e"], AbRv=h["recon_e"], AbSw=h["wrong_program"][1], AbRw=h["wrong_program"][0])
pc = jl(os.path.join(ROOT, "exp/results/EXP-089/per_clip_main.jsonl"))
rows = sorted({r["row"] for r in pc}); print("EXP-089 rows", rows)
rr = [r for r in rows if "econ" in r][0]; sr = [r for r in rows if "imul" in r or "sim" in r.lower()][0]
c = lambda row, f: sum(f(r) for r in pc if r["row"] == row)
n_r, n_s = c(rr, lambda r: 1), c(sr, lambda r: 1)
assert (n_r, n_s) == (100, 100)
e_r, e_s = c(rr, lambda r: bool(r["pass_e"])), c(sr, lambda r: bool(r["pass_e"]))
w_r, w_s = c(rr, lambda r: r["category"] == "program_wrong"), c(sr, lambda r: r["category"] == "program_wrong")
assert (e_r, e_s, w_r, w_s) == (38, 22, 32, 48), (e_r, e_s, w_r, w_s)
M.update(AbSn=e_s, AbRn=e_r, AbSm=w_s, AbRm=w_r)
pb8 = jl(os.path.join(ROOT, "exp/results/EXP-089/per_clip_sbest8.jsonl"))
b8 = sum(bool(r["pass_e"]) for r in pb8)
assert (len(pb8), b8) == (100, 24), (len(pb8), b8)  # the simulation-only agent's eight renders re-picked by measurement, D-460
M.update(AbBn=b8)
pu = jl(os.path.join(ROOT, "exp/results/EXP-093/per_clip_s2pick.jsonl"))
u_e, u_w = sum(bool(r["pass_e"]) for r in pu), sum(r["category"] == "program_wrong" for r in pu)
assert (len(pu), u_e, u_w) == (100, 44, 23), (len(pu), u_e, u_w)  # cap lifted, measurement picks from eight renders of the final program (EXP-093, D-491; recomputed D-525)
M.update(AbUn=u_e, AbUm=u_w)
# Second measurer on the same delivered clips of the four arms (EXP-103, D-546; spec and read103.py), fixed denominator 100; never called independent: it shares our per-event fits.
r103 = open(os.path.join(ROOT, "readouts/readouts/e103/read103_out.txt")).read()
a103 = {k: int(re.search(re.escape(k) + r": passes (\d+) / 100", r103).group(1)) for k in ("Reconciliation", "Simulation-only", "S_best8_m", "S' + pick")}
assert a103 == {"Reconciliation": 56, "Simulation-only": 20, "S_best8_m": 38, "S' + pick": 56}, a103
M.update(AbRa=a103["Reconciliation"], AbSa=a103["Simulation-only"], AbBa=a103["S_best8_m"], AbUa=a103["S' + pick"])

# Fig. A (c) (float redraw fig68, D-665, 11-11): second generator, Cosmos-Transfer2.5, 600 new collision tasks (EXP-070, D-425 / D-427), agent (A) minus
# simulation-only agent (V) on seed group 1 (V ran one group), under the independent measurer (mind, registered) and the second measurer (malt): the two
# differences of Tab. 5(b) (tables/external.tex prints +5.2 and +3.5). The second measurer's absolute rates of this run are printed nowhere, so the panel draws differences.
r70 = j("readouts/readouts/e070/readout70.json")
assert r70["n_tasks"] == 600 and r70["main_instrument"] == "mind"
d70 = {k: r70["instruments"][k]["diffs"]["A-V"] for k in ("mind", "malt")}
assert all(v["groups_used"] == [1] for v in d70.values()), d70
M.update(AcDi=100 * d70["mind"]["diff"], AcDs=100 * d70["malt"]["diff"])
assert ("%+.1f" % M["AcDi"], "%+.1f" % M["AcDs"]) == ("+5.2", "+3.5"), (M["AcDi"], M["AcDs"])
# mean generator calls per task, printed at one decimal only ("1.3 calls against 7.9", Sec. 4.6): V ran group 1 only (599 episodes, supp. prints 7.88);
# A is the two-group mean of the readout (1.2988; supp. prints group 1 as 1.29, recomputed from the bills; both are 1.3 at one decimal)
c70 = r70["stats"]["orig"]
assert c70["V"]["n_episodes"] == 599 and c70["A"]["n_episodes"] == 1198
assert abs(c70["V"]["mean_calls_used"] - 4720 / 599) < 1e-3, c70["V"]
M.update(AcCo=773 / 599, AcCs=c70["V"]["mean_calls_used"])  # agent: first seed group, as the two differences (D-425: 773 calls in 599 episodes, counted from the bills; the readout's mean_calls_used pools both groups, 1.2988). Simulation-only agent: one group, 4720 / 599
assert ("%.1f" % M["AcCo"], "%.1f" % M["AcCs"]) == ("1.3", "7.9"), (M["AcCo"], M["AcCs"])

# Fig. B (a): 27B on the 300 test tasks (the numbers of tab:main). meas = online training on hard tasks (R2).
Tr = T["training_27B_test300"]["rows"]
for tag, k in (("St", "start"), ("Vl", "vlm"), ("Si", "sim"), ("Me", "r2")):
    M["Ba%sv" % tag], M["Ba%so" % tag] = Tr[k]["pass_e"], Tr[k]["pass_m014"]
# Fig. B (a), 76 hard tasks (float redraw fig68, D-665, 11-11): verified check with the legality rule, measurement filter (online, R2) against the VLM-judge
# filter trained on the same candidates (vlmB), three seeds, denominator 3 x 76 (EXP-092, D-503, D-531; Sec. 4.5 prints 63.2 against 52.2, supp.
# tab:s-text-ci the difference 11.0 with 144 / 228 against 119 / 228 in its comment). Read from the authors' readout (read_e.py -> read_e_out.txt):
# the per-seed "e+legal" counts, cross-checked against its "e AND common_ok" line (the line without the legality rule gives 63.6 and is not used).
o92 = open(os.path.join(ROOT, "readouts/readouts/e092/read_e_out.txt")).read()
leg, run = {}, None
for line in o92.splitlines():
    mm = re.match(r"e45t0-(r2|vlmB)_s(\d) ", line)
    if mm:
        run = (mm.group(1), int(mm.group(2))); continue
    mm = re.match(r"\s+s(\d) cats .* e\+legal (\d+) ", line)
    if mm:
        assert run and int(mm.group(1)) == run[1] and run not in leg, (line, run)
        leg[run], run = int(mm.group(2)), None
assert sorted(leg) == sorted((g, s) for g in ("r2", "vlmB") for s in range(3)), leg
k_me, k_vl = sum(leg[("r2", s)] for s in range(3)), sum(leg[("vlmB", s)] for s in range(3))
assert (k_me, k_vl) == (144, 119), (k_me, k_vl)
mm = re.search(r"R2 - vlmB e AND common_ok \{'R2': np\.float64\(([\d.]+)\), 'vlmB': np\.float64\(([\d.]+)\)", o92)
assert mm and (float(mm.group(1)), float(mm.group(2))) == (round(pct(k_me, 228), 2), round(pct(k_vl, 228), 2)), mm and mm.groups()
M.update(BaHmv=pct(k_me, 228), BaHvv=pct(k_vl, 228))
assert ("%.1f" % M["BaHmv"], "%.1f" % M["BaHvv"]) == ("63.2", "52.2")

# Fig. B (b): 120 new hard tasks (main-pool measurement filter, rft31, three checkpoints); 40 sealed tasks (R2, three checkpoints).
t79 = jl(os.path.join(ROOT, "exp/results/EXP-079/final/table.jsonl"))
lv = lambda arm, s: pct(sum(r["pass"] for r in t79 if r["ruler"] == "m014" and r["arm"] == arm and r["seed"] == s), 120)
St = [lv("sft", s) for s in range(3)]; Po = [lv("post", s) for s in range(3)]
assert [round(x, 1) for x in St] == [41.7, 44.2, 43.3] and [round(x, 1) for x in Po] == [68.3, 55.8, 80.0]
# Verified: from exp/results/EXP-079/e/per_clip_gated.jsonl, means recomputed in readouts/readouts/e079e/recompute79e.json
Ev = [40.8, 33.3, 35.8]; Pv = [54.2, 45.0, 60.0]
re79 = j("readouts/readouts/e079e/recompute79e.json")["pe"]
assert round(100 * re79["sft"], 1) == 36.7 and round(100 * re79["post"], 1) == 53.1
M.update(BbSo=sum(St) / 3, BbPo=sum(Po) / 3, BbSv=100 * re79["sft"], BbPv=100 * re79["post"])
for i in range(3):
    M["BbPoD%s" % "abc"[i]] = Po[i]; M["BbPvD%s" % "abc"[i]] = Pv[i]
e45 = j("exp/results/EXP-045/t0/e45t0_readout.json")["arms"]
So = [100 * e45["r2_s%d" % s]["t43hs40"]["F_meas"]["rate"] for s in range(3)]
assert [round(x, 1) for x in So] == [72.5, 75.0, 60.0] and e45["sft27_v0"]["t43hs40"]["F_meas"]["k"] == 0
Sv = [52.5, 70.0, 60.0]  # EXP-083 Hard76 e under the EXP-045 legality rule, D-387
assert round(sum(Sv) / 3, 1) == 60.8
M.update(BbCo=sum(So) / 3, BbCv=sum(Sv) / 3)
for i in range(3):
    M["BbCoD%s" % "abc"[i]] = So[i]; M["BbCvD%s" % "abc"[i]] = Sv[i]

tex = ["% GENERATED by paper/tools/make_p8_figs.py. Do not edit."] + ["\\gdef\\p%s{%.2f}" % (k, v) for k, v in sorted(M.items())]
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT + ".tmp", "w").write("\n".join(tex) + "\n"); os.replace(OUT + ".tmp", OUT)
for k, v in sorted(M.items()):
    print(k, round(v, 2))
