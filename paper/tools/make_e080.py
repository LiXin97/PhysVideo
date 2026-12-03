#!/usr/bin/env python3
"""Supp. numbers for EXP-080 v2, the reference-consistency test (D-324, 11-03; spec exp/queue/EXP-080-v2.md).

Each of 120 tasks (P2 projectiles, P3 bounces, P5 collisions; 40 each) has two programs, A (the hidden reference's program)
and B (one requested quantity changed), each rendered with the same two render seeds (240 pairs). A verifier's ranking
preference for the video driven by the reference program is 1 / 0 / 0.5 per pair (A first / B first / tie or missing score),
averaged over a task's pairs and then over tasks; 95% intervals from 10,000 task bootstraps stratified by family, default_rng(0).
Main reading: pairs with close peak optical flow (max/min F_peak <= 1.15, neither clip near-still), three families pooled.

Input: exp/results/EXP-080/v2/formal/readout_formal.json (e80_readout.py; sha256 checked below). Values are
asserted against D-324 (recomputed them from pairs.jsonl with readouts/readouts/e080v2/chk80.py).
Writes paper/figures/gen/e080_data.tex (\\RC... macros) and paper/tables/s_e080.tex, paper/tables/s_e080_flow.tex.
Usage (repo root): python3 paper/tools/make_e080.py
"""
import json, os, hashlib
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RO = os.path.join(ROOT, "exp/results/EXP-080/v2/formal/readout_formal.json")
OUT = os.path.join(ROOT, "paper/figures/gen/e080_data.tex")
TAB = os.path.join(ROOT, "paper/tables/s_e080.tex")
TABF = os.path.join(ROOT, "paper/tables/s_e080_flow.tex")
assert hashlib.sha256(open(RO, "rb").read()).hexdigest().startswith("c2bc9998509e2ab4"), "readout_formal.json changed"
r = json.load(open(RO))
assert r["experiment_incomplete"] is False and r["pairs_complete"] == r["pairs_total"] == 240 and r["pairs_not_finished"] == 0
assert r["families_in_combined_close_reading"] == ["P2", "P3", "P5"] and r["close_descriptive_only"] == []
assert r["bootstrap"] == {"draws": 10000, "seed": 0, "stratified_by": "family", "unit": "task"}
assert r["close_rule"] == {"ratio_max": 1.15, "near_still_fraction_of_median_A": 0.1}

d3 = lambda x: str(Decimal(repr(float(x))).quantize(Decimal("0.001"), ROUND_HALF_UP))
d2 = lambda x: str(Decimal(repr(float(x))).quantize(Decimal("0.01"), ROUND_HALF_UP))
V = {"m014": "O", "mind": "I", "malt": "A", "vlm": "V", "wmr": "W"}      # ours, independent, second (reads the program), VLM judge, WMReward
F = {"P2": "two", "P3": "three", "P5": "five"}
M = {}


def put(key, c):
    """value + interval; flag: 1 = interval wholly above 0.5, 0 = includes 0.5, -1 = wholly below 0.5"""
    lo, hi = c["ci95"]
    M[key] = d3(c["value"]); M[key + "Lo"] = d3(lo); M[key + "Hi"] = d3(hi)
    return 1 if lo > 0.5 else (-1 if hi < 0.5 else 0)


SIG = {}
for v, t in V.items():
    R = r["readings"][v]
    for sc in ("sens1", "sens2"):            # no pair has a missing score, so both registered sensitivity readings equal the main one
        assert json.dumps(R[sc], sort_keys=True) == json.dumps(R["main"], sort_keys=True), (v, sc)
    for sub, s in (("close", "c"), ("all", "a"), ("common_all", "m")):
        SIG[t + s] = put("RC" + t + s, R["main"][sub]["combined"])
        for f, ft in F.items():
            SIG[t + s + ft] = put("RC" + t + s + ft, R["main"][sub]["per_family"][f])
    for f in F:                               # wording in the readout matches the interval rule
        w = R["main"]["close"]["per_family"][f]["wording"]
        assert w.startswith("prefers the reference") == (SIG[t + "c" + F[f]] == 1), (v, f, w)
for v, t in (("m014", "O"), ("mind", "I"), ("vlm", "V")):
    for sc in ("sens1", "sens2"):
        assert json.dumps(r["request_swap"][v][sc], sort_keys=True) == json.dumps(r["request_swap"][v]["main"], sort_keys=True)
    S = r["request_swap"][v]["main"]
    for sub, s in (("close", "s"), ("all", "sa")):
        SIG[t + s] = put("RC" + t + s, S[sub]["after_swap_prefers_B"]["combined"])
        for f, ft in F.items():
            SIG[t + s + ft] = put("RC" + t + s + ft, S[sub]["after_swap_prefers_B"]["per_family"][f])
        o = S[sub]["original_request_prefers_A"]["combined"]["value"]
        assert abs(o - r["readings"][v]["main"][sub]["combined"]["value"]) < 1e-12, (v, sub)

# D-324: main reading, close pairs pooled (92 tasks / 127 pairs)
assert [M[k] for k in ("RCOc", "RCOcLo", "RCOcHi")] == ["0.976", "0.946", "0.997"], M["RCOc"]
assert [M[k] for k in ("RCIc", "RCIcLo", "RCIcHi")] == ["0.810", "0.739", "0.875"]
assert [M[k] for k in ("RCVc", "RCVcLo", "RCVcHi")] == ["0.514", "0.438", "0.587"]
assert [M[k] for k in ("RCWc", "RCWcLo", "RCWcHi")] == ["0.418", "0.326", "0.511"]
assert [M[k] for k in ("RCAc", "RCAcLo", "RCAcHi")] == ["0.984", "0.957", "1.000"]
assert [M[k] for k in ("RCIctwo", "RCIctwoLo", "RCIctwoHi", "RCIcthree", "RCIcfive")] == ["0.688", "0.500", "0.854", "0.768", "0.913"]
assert r["readings"]["mind"]["main"]["close"]["per_family"]["P2"]["ci95"][0] == 0.5 and SIG["Ictwo"] == 0   # lower bound exactly 0.5: 'no detectable'
assert [M["RC" + t + "a"] for t in "OIAVW"] == ["0.981", "0.823", "0.958", "0.500", "0.496"]
assert [M[k] for k in ("RCOs", "RCOsLo", "RCOsHi", "RCIs", "RCIsLo", "RCIsHi", "RCVs")] == ["0.986", "0.970", "1.000", "0.902", "0.853", "0.946", "0.489"]  # readout file gives 0.970 for this lower bound; D-324 add. 3 corrects the D-324 text (0.967 was research's recompute, other draw order)
assert (d2(r["request_swap"]["vlm"]["main"]["close"]["after_swap_prefers_B"]["combined"]["ci95"][0]),
        d2(r["request_swap"]["vlm"]["main"]["close"]["after_swap_prefers_B"]["combined"]["ci95"][1])) == ("0.42", "0.55")
assert all(SIG[k] == 1 for k in ("Oc", "Ic", "Ac", "Os", "Is")) and SIG["Vc"] == SIG["Wc"] == SIG["Vs"] == 0
neg = [k for k, s in SIG.items() if s == -1]   # spec rule: an interval wholly below 0.5 is written as a preference for B, not explained away
assert neg == [], neg

# pairs and tasks
cs = r["close_stats"]
assert [(cs[f]["close_pairs"], cs[f]["close_tasks"]) for f in F] == [(26, 24), (35, 28), (66, 40)]
for f, ft in F.items():
    M["RCnp" + ft] = str(cs[f]["close_pairs"]); M["RCnt" + ft] = str(cs[f]["close_tasks"])
    M["RCrate" + ft] = str((Decimal(repr(cs[f]["close_rate"])) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP))
    M["RCstill" + ft] = str(cs[f]["not_close_reasons"].get("near_still", 0))
assert (M["RCstilltwo"], M["RCstillthree"], M["RCstillfive"]) == ("0", "3", "0")
cc = r["readings"]["m014"]["main"]["close"]["combined"]
M["RCnp"] = str(cc["n_pairs"]); M["RCnt"] = str(cc["n_tasks"]); assert (M["RCnp"], M["RCnt"]) == ("127", "92")
cm = r["readings"]["m014"]["main"]["common_all"]["combined"]
M["RCnpm"] = str(cm["n_pairs"]); M["RCntm"] = str(cm["n_tasks"]); assert (M["RCnpm"], M["RCntm"]) == ("173", "97")
assert r["common_subset_sizes"]["all_five"] == 173
# win / loss / tie over all 240 pairs (ties: both scored and equal; tie_inf: both +inf); no missing scores
K = r["class_counts_all_pairs"]
for v, t in V.items():
    a = K[v]["all"]; assert set(a) <= {"win", "loss", "tie", "tie_inf"} and sum(a.values()) == 240, (v, a)
    M["RC" + t + "win"] = str(a.get("win", 0)); M["RC" + t + "loss"] = str(a.get("loss", 0)); M["RC" + t + "tie"] = str(a.get("tie", 0) + a.get("tie_inf", 0))
assert [(M["RC" + t + "win"], M["RC" + t + "loss"], M["RC" + t + "tie"]) for t in "OIAVW"] == \
    [("233", "2", "5"), ("185", "30", "25"), ("228", "8", "4"), ("70", "70", "100"), ("119", "121", "0")]
assert all(K[v]["all"].get("tie", 0) == 0 for v in ("m014", "mind", "malt")) and K["vlm"]["all"].get("tie_inf", 0) == 0
# near-still thresholds (px / frame) for the supp. text
for f, ft in F.items():
    M["RCthr" + ft] = d3(r["still_threshold_F_peak"][f])

L = ["% GENERATED by paper/tools/make_e080.py from exp/results/EXP-080/v2/formal/readout_formal.json (sha256 c2bc9998509e2ab4"
     "; D-324). Do not edit."]
L += ["\\gdef\\%s{%s}" % (k, v) for k, v in M.items()]
s = "\n".join(L) + "\n"
open(OUT + ".tmp", "w").write(s); os.replace(OUT + ".tmp", OUT)

# Tab. S-e080: verifier x (close pairs by family, pooled close, all pairs, request swapped)
def cell(t, s, ft=""):
    k = "RC" + t + s + ft
    body = "\\begin{tabular}[t]{@{}c@{}}\\%s\\\\[-1pt]{\\scriptsize[\\%sLo, \\%sHi]}\\end{tabular}" % (k, k, k)
    return body if SIG[t + s + ft] == 1 else "\\gy{%s}" % body


ROWS = [("Video only, scored against the request", [("O", "ours"), ("I", "independent")]),
        ("Reads the request", [("V", "Qwen3.5-397B judge")]),
        ("Reads each video's program", [("A", "second")]),
        ("Does not read the request", [("W", "WMReward")])]
T = ["% GENERATED by paper/tools/make_e080.py (EXP-080 v2, D-324). Do not edit.",
     "\\begin{table*}[t]", "  \\centering", "  \\footnotesize", "  \\setlength{\\tabcolsep}{5pt}",
     "  \\newcommand{\\gy}[1]{\\textcolor{black!45}{#1}}",
     "  \\begin{tabular}{@{}l c c c c c c@{}}", "    \\toprule",
     "    & \\multicolumn{4}{c}{Peak optical flow close} & & Request swapped \\\\", "    \\cmidrule(lr){2-5}",
     "    Verifier & Projectiles & Bounces & Collisions & Pooled & All pairs & (prefers $B$) \\\\",
     "    \\quad pairs (tasks) & \\RCnptwo\\ (\\RCnttwo) & \\RCnpthree\\ (\\RCntthree) & \\RCnpfive\\ (\\RCntfive) & \\RCnp\\ (\\RCnt) & 240 (120) & \\RCnp\\ (\\RCnt) \\\\",
     "    \\midrule"]
for hd, rows in ROWS:
    T.append("    \\multicolumn{7}{@{}l}{\\textit{%s}} \\\\" % hd)
    for t, name in rows:
        sw = cell(t, "s") if t in "OIV" else "--"
        T.append("    \\quad %s & %s & %s & %s & %s & %s & %s \\\\[2pt]" % (name, cell(t, "c", "two"), cell(t, "c", "three"), cell(t, "c", "five"),
                                                                       cell(t, "c"), cell(t, "a"), sw))
T += ["    \\bottomrule", "  \\end{tabular}",
      "  \\caption{\\textbf{Reference-consistency test.} Each verifier's preference for the video driven by the reference program over the one with a changed requested quantity (0.5: chance), with 95\\% intervals; the last column gives the preference for the changed video after its value becomes the request. Grey: the interval includes 0.5.}",
      "  \\label{tab:s-e080}", "\\end{table*}"]
open(TAB + ".tmp", "w").write("\n".join(T) + "\n"); os.replace(TAB + ".tmp", TAB)

# Tab. S-e080-flow: per family, close rate and quantiles of F_peak, F_mean (A and B) and the F_peak ratio
Q = ["10", "25", "50", "75", "90"]
TF = ["% GENERATED by paper/tools/make_e080.py (EXP-080 v2 close_stats, D-324). Do not edit.",
      "\\begin{table}[t]", "  \\centering", "  \\footnotesize", "  \\setlength{\\tabcolsep}{4pt}",
      "  \\begin{tabular}{@{}l r r r r r@{}}", "    \\toprule",
      "    Quantile & 10\\% & 25\\% & 50\\% & 75\\% & 90\\% \\\\", "    \\midrule"]
NAMES = {"P2": "Projectiles", "P3": "Bounces", "P5": "Collisions"}
for f, ft in F.items():
    c = cs[f]
    TF.append("    \\multicolumn{6}{@{}l}{\\textit{%s: %d of %d pairs close (%s\\%%)}} \\\\" % (NAMES[f], c["close_pairs"], c["pairs"], M["RCrate" + ft]))
    for key, lab in (("F_peak_A", "peak flow, $A$"), ("F_peak_B", "peak flow, $B$"), ("F_mean_A", "mean flow, $A$"), ("F_mean_B", "mean flow, $B$"),
                     ("F_peak_ratio", "peak-flow ratio")):
        TF.append("    \\quad %s & %s \\\\" % (lab, " & ".join(d2(c[key][q]) for q in Q)))
TF += ["    \\bottomrule", "  \\end{tabular}",
       "  \\caption{\\textbf{Optical flow of the test pairs} (pixels per frame; ratio: larger over smaller peak flow of a pair).}",
       "  \\label{tab:s-e080-flow}", "\\end{table}"]
open(TABF + ".tmp", "w").write("\n".join(TF) + "\n"); os.replace(TABF + ".tmp", TABF)
print(s); print("\n".join(T)); print("\n".join(TF))
