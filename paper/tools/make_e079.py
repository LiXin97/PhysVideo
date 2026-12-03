#!/usr/bin/env python3
"""Numbers for the two tests on new hard tasks (supp. sec:s-train, main Sec. 4.5): EXP-079 (D-323, 11-03; the
registered confirmation on 120 tasks generated after registration) and EXP-075 (D-305 addenda 45, 45 bis (Xiaoxin A: supp.
only, next to 031c), 45 bis 2, 46; registered readout kept as is, m-alt-v2.1 as a post-hoc robustness check).

Inputs (sha256 prefixes checked below):
- exp/results/EXP-079/final/readout.json (frozen tools/exp079/e79_readout.py), readout_alt_scorespass.json
  (precision variant: one cell scored from the bill's four significant digits), table.jsonl (720 cells x rulers).
- exp/results/EXP-075/readout.json (registered, m-alt-v2) and readout_v2_1.json (post hoc, m-alt-v2.1).
Post-hoc descriptive numbers recomputed from table.jsonl with the authors' readouts/readouts/e079/{decomp,
both_measurable}.py (same pairs, same bootstrap: per-task mean of kept pairs, default_rng(0), 10,000 x n draws at once) and
asserted against their *_out.txt.
Writes paper/figures/gen/e079_data.tex (\\EN... = EXP-079, \\EO... = EXP-075) and paper/tables/s_e079_cov.tex
(unmeasurable share of delivered videos per arm x task kind x run, three rulers + m-ind on P5).
Usage (repo root): python3 paper/tools/make_e079.py (11-03)
"""
import json, os, hashlib
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
E9 = os.path.join(ROOT, "exp/results/EXP-079/final"); E5 = os.path.join(ROOT, "exp/results/EXP-075")
OUT = os.path.join(ROOT, "paper/figures/gen/e079_data.tex"); TAB = os.path.join(ROOT, "paper/tables/s_e079_cov.tex")
pct = lambda x: str((Decimal(repr(float(x))) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP))
def sha(p, pre):
    assert hashlib.sha256(open(p, "rb").read()).hexdigest().startswith(pre), (p, "changed")
sha(os.path.join(E9, "readout.json"), "88a2092a0aab5cd1"); sha(os.path.join(E9, "table.jsonl"), "6bcb091f762ca002")
sha(os.path.join(E9, "readout_alt_scorespass.json"), "79d40e38e87e95c2")
R9 = json.load(open(os.path.join(E9, "readout.json"))); A9 = json.load(open(os.path.join(E9, "readout_alt_scorespass.json")))
R5 = json.load(open(os.path.join(E5, "readout.json"))); V5 = json.load(open(os.path.join(E5, "readout_v2_1.json")))
assert R9["established"] is True and R9["status"] == "established" and R9["second_ruler_opposite"] is False
assert all(v == 0 for v in R9["grid"]["n_missing_cells"].values())
M = {}
def con(prefix, c, keyA="mean_post", keyB="mean_sft"):
    M[prefix + "d"] = pct(c["diff"]); M[prefix + "dLo"] = pct(c["lo"]); M[prefix + "dHi"] = pct(c["hi"])
    if keyA in c: M[prefix + "R"] = pct(c[keyA]); M[prefix + "V"] = pct(c[keyB])

# ---- EXP-079 (post = trained, sft = start) ----
mn = R9["main_post_minus_sft"]
con("ENm", mn["m014"]); con("ENa", mn["malt21"]); con("ENf", mn["malt"]); con("ENi", mn["mind"])
con("ENp", A9["main_post_minus_sft"]["m014"])  # precision variant
assert mn["malt21"]["checkable"] is True and mn["malt"]["checkable"] is False and mn["m014"]["checkable"] is False
sh = lambda r: [v["share"] for arm in ("sft", "post") for v in mn[r]["coverage"][arm].values()]
M["ENaMax"] = pct(max(sh("malt21")))
over = lambda r: sorted((arm, k) for arm in ("sft", "post") for k, v in mn[r]["coverage"][arm].items() if v["share"] > 0.30)
assert over("malt21") == [] and over("m014") == [("sft", "C3|s1"), ("sft", "C3|s2")], over("m014")
assert len(over("malt")) == 4
M["ENmxA"] = pct(mn["m014"]["coverage"]["sft"]["C3|s1"]["share"]); M["ENmxB"] = pct(mn["m014"]["coverage"]["sft"]["C3|s2"]["share"])
M["ENfOver"] = str(len(over("malt")))
bs = R9["secondary"]["by_seed_slot"]
for i, s in enumerate(("s0", "s1", "s2")):
    c = bs[s]["m014"]; assert c["lo"] > 0; M["ENs" + "ABC"[i]] = pct(c["diff"])
    c = bs[s]["malt21"]; assert c["lo"] > 0; M["ENsa" + "ABC"[i]] = pct(c["diff"])
bf = R9["secondary"]["by_family"]
con("ENcC", bf["C3"]["m014"]); con("ENcP", bf["P5"]["m014"])
mc = R9["secondary"]["mean_calls"]; M["ENcallR"] = "%.2f" % mc["post"]; M["ENcallV"] = "%.2f" % mc["sft"]
M["ENn"] = str(mn["m014"]["n_tasks"]); M["ENnC"] = "90"; M["ENnP"] = str(mn["mind"]["n_tasks"])
# post hoc: measurable share of delivered and pass rate among measurable (decomp.py), both-measurable pairs (both_measurable.py)
rows = [json.loads(l) for l in open(os.path.join(E9, "table.jsonl")) if l.strip()]
for ruler, tag in (("m014", "m"), ("malt21", "a")):
    for arm, t2 in (("post", "R"), ("sft", "V")):
        X = [r for r in rows if r["ruler"] == ruler and r["arm"] == arm]
        d = sum(r["delivered"] for r in X); m = sum(r["delivered"] and r["measurable"] for r in X); p = sum(r["pass"] for r in X)
        M["ENdm" + tag + t2] = pct(m / d); M["ENdp" + tag + t2] = pct(p / m)
assert (M["ENdmmR"], M["ENdmmV"], M["ENdpmR"], M["ENdpmV"]) == ("92.9", "78.1", "77.8", "58.7"), M
assert (M["ENdmaR"], M["ENdmaV"], M["ENdpaR"], M["ENdpaV"]) == ("87.6", "76.3", "86.5", "67.4"), M
G = {(r["ruler"], r["arm"], r["seed"], r["task"]): r for r in rows}
ids = sorted({k[3] for k in G}); ok = lambda r: r["delivered"] and r["measurable"]
for ruler, tag in (("m014", "m"), ("malt21", "a"), ("mind", "i")):
    T = [t for t in ids if (ruler, "post", 0, t) in G]; per = []; kept = tot = 0
    for t in T:
        dd = []
        for s in (0, 1, 2):
            a, b = G[(ruler, "post", s, t)], G[(ruler, "sft", s, t)]; tot += 1
            if ok(a) and ok(b): dd.append(a["pass"] - b["pass"]); kept += 1
        if dd: per.append(np.mean(dd))
    per = np.array(per); rng = np.random.default_rng(0); ms = per[rng.integers(0, len(per), (10000, len(per)))].mean(1)
    M["ENb" + tag] = pct(per.mean()); M["ENb" + tag + "Lo"] = pct(np.percentile(ms, 2.5)); M["ENb" + tag + "Hi"] = pct(np.percentile(ms, 97.5))
    M["ENb" + tag + "K"] = str(kept); M["ENb" + tag + "N"] = str(tot)
# both_measurable_out.txt: m014 0.2123 [0.1246, 0.3]; malt21 0.2033 [0.115, 0.2917]; mind 0.2056 [0.05, 0.3667]
assert [M[k] for k in ("ENbm", "ENbmLo", "ENbmHi", "ENba", "ENbaLo", "ENbaHi", "ENbi", "ENbiLo", "ENbiHi")] == \
    ["21.2", "12.5", "30.0", "20.3", "11.5", "29.2", "20.6", "5.0", "36.7"], M
# D-323 numbers
assert [M[k] for k in ("ENmd", "ENmdLo", "ENmdHi", "ENmR", "ENmV", "ENad", "ENadLo", "ENadHi", "ENaMax", "ENfd", "ENfdLo", "ENfdHi",
                       "ENid", "ENidLo", "ENidHi", "ENpd", "ENpdLo", "ENpdHi", "ENmxA", "ENmxB", "ENsA", "ENsB", "ENsC",
                       "ENcCd", "ENcPd", "ENcallR", "ENcallV")] == \
    ["25.0", "18.3", "31.9", "68.1", "43.1", "23.1", "16.7", "29.4", "26.5", "19.2", "13.3", "25.0",
     "18.9", "5.6", "33.3", "24.7", "17.8", "31.7", "30.1", "32.9", "26.7", "11.7", "36.7", "27.8", "16.7", "4.10", "5.36"], M

# ---- EXP-075 (A = measurement filter, B = start; step 2: measurement minus simulation filter) ----
s1, v1 = R5["step1_meas_minus_sft"], V5["step1_meas_minus_sft"]
assert R5["step1_holds"] is False and s1["malt"]["checkable"] is False and v1["malt"]["checkable"] is True
con("EOm", s1["m014"], "mean_A", "mean_B"); con("EOa", s1["malt"], "mean_A", "mean_B"); con("EOv", v1["malt"], "mean_A", "mean_B")
con("EOi", s1["mind"], "mean_A", "mean_B")
assert s1["malt"]["coverage_over_30pct"] == ["sft C3|s1"]; M["EOaMax"] = pct(s1["malt"]["coverage"]["sft"]["C3|s1"]["share"])
con("EOs", R5["step2_meas_minus_sim"]["m014"]); con("EOsv", V5["step2_meas_minus_sim"]["malt"])
assert [M[k] for k in ("EOmd", "EOmdLo", "EOmdHi", "EOmR", "EOmV", "EOad", "EOaMax", "EOvd", "EOvdLo", "EOvdHi", "EOid", "EOidLo",
                       "EOidHi", "EOsd", "EOsdLo", "EOsdHi", "EOsvd", "EOsvdLo", "EOsvdHi")] == \
    ["18.3", "11.4", "25.3", "73.3", "55.0", "15.6", "37.5", "15.0", "8.6", "21.7", "-4.4", "-17.8", "8.9",
     "3.6", "-1.7", "9.2", "-0.6", "-5.6", "4.4"], M
neg = lambda v: v.replace("-", "$-$")
L = ["% GENERATED by paper/tools/make_e079.py from exp/results/EXP-079/final/{readout.json 88a2092a, readout_alt_scorespass.json,"
     " table.jsonl 6bcb091f} (<RUN_COMMIT>; D-323) and exp/results/EXP-075/{readout.json, readout_v2_1.json} (D-305 add. 45, 46). Do not edit."]
L += ["\\gdef\\%s{%s}" % (k, neg(v)) for k, v in M.items()]
s = "\n".join(L) + "\n"; open(OUT + ".tmp", "w").write(s); os.replace(OUT + ".tmp", OUT)

# ---- coverage table (supp.) ----
cov = lambda r, arm, k: mn[r]["coverage"][arm].get(k)
def cell(r, arm, k):
    v = cov(r, arm, k)
    if v is None or (r == "mind" and not k.startswith("P5")): return "--"
    x = pct(v["share"]); return "\\textbf{%s}" % x if v["share"] > 0.30 else x
T = ["% GENERATED by paper/tools/make_e079.py (EXP-079 readout.json coverage; D-323). Do not edit.",
     "\\begin{table}[t]", "  \\centering", "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}", "  \\begin{tabular}{@{}l l c r r r r@{}}", "    \\toprule",
     "    Arm & Tasks & Run & Ours & Second (rev.) & Second & Indep. \\\\", "    \\midrule"]
for arm, an in (("sft", "Start"), ("post", "Trained")):
    for fam, fn in (("C3", "two-event (90)"), ("P5", "collision (30)")):
        for i in range(3):
            k = "%s|s%d" % (fam, i)
            first = an if (fam == "C3" and i == 0) else ""; tn = fn if i == 0 else ""
            T.append("    %s & %s & %d & %s & %s & %s & %s \\\\" % (first, tn, i + 1, cell("m014", arm, k), cell("malt21", arm, k),
                                                                cell("malt", arm, k), cell("mind", arm, k)))
    if arm == "sft": T.append("    \\midrule")
T += ["    \\bottomrule", "  \\end{tabular}",
      "  \\caption{\\textbf{Unmeasurable share of delivered videos on the 120 new hard tasks (\\%).} Per arm, kind of task and run;"
      " bold: above the registered 30\\% limit.}", "  \\label{tab:s-e079-cov}", "\\end{table}"]
t = "\n".join(T) + "\n"; open(TAB + ".tmp", "w").write(t); os.replace(TAB + ".tmp", TAB)
print(s); print(t)
