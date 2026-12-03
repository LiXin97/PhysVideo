"""D-665 float tab4 (draft 11-11): printed order Indep., Verified | Test (= the former Pass), Unseen, Hard | Unmeas., Calls, under the column groups of
tables/main_results.tex (Outside the loop, Our measurer); the Trained-policy block (four 27B rows) is written to tables/gen/main_train.tex (\\MainTrainBody)
for supp. tab:s-train-rows (tables/s_train_rows.tex) and no longer to Tab. 4; its cells, gains and asserts are unchanged.
D-661 (11-10): printed column order Verified, Indep., Hard, Unseen, Pass, Unmeas., Calls (ORDER below; the lists further down keep the older order);
Unmeas. of every row = no measurable video whatever the gate says, checked against research's agg.json; 27B meas. filter Unseen 83.9 from 251 / 299.
W113 (11-05): layout B below + Verified column (D-386; 397B and controlled render from pass_e_paper.json, gains from tab4_e_TAprime.json) + training rows T-A' (D-381 item 3, tab4_e_TAprime.json; gains over the VLM filter; no Indep.). A grey Verified gain prints \\Gg.
Tab. 4 (tab:main) body, layout W104 B (the authors, PV group 11-04): 13:48 'shorten the no-agent part, no ceilings, no
control edits, baseline and ours as two rows'; 14:01 'only model names, the Checker column is messy'; 14:07 'no bars, prettier';
14:16 'style 2, group names vertical'; 14:25 'A; the 397B block only Checker'; 14:33 'the Method column still looks messy', 'no room
for the other agents of Table 1?'; 15:12 'B' (one Method column; a planner's first row is its simulation-only run, our row '+ Ours').
Writes tables/gen/main_compact.tex: \\MainCompactBody. Every cell is read from its source here; the macros it uses (\\G, \\NA,
\\rotlab, \\gstrut, \\ourrow) are set in tables/main_results.tex.

Rows (label column, Method, Unseen, Hard, Pass, Indep., Unmeas., Calls):
  Video only     T2V; T2V + VLM judge; T2V + WMReward (best of 8); Controlled render  <- tables/gen/main_rows.tex (*Ind macros;
                 cells 8 Pass, 9 Unmeas., 10 Calls, 11 Indep., 13 Unseen 300), Hard <- tables/gen/hard76_paper.json;
                 T2V + VeriPhy [veriphy]: official evaluator as the selector, cells written below (D-412 add. 1)
  Other agents   VideoCoCo [videococo] (one call), PhysAgent [physagent] + VLM judge (best of 8), Qwen3.5-397B + Ours, on the same
 100 test tasks drawn in advance: not yet run (keys, 14:4x)
  Checker        Qwen3.5-397B (simulation-only [PhysAgent, WBP]); + Ours (reconciliation)  <- same; gains <- tab4_delta.json 'rec'
  Frontier LLMs  per planner: '<model>' (simulation-only) and '+ Ours'             <- exp/results/EXP-007g (astra_row.json,
                 astra_unmeas.txt, opus_locked_row.json, opus_mind_row.json, opus_simonly_row.json); gains <- tab4_delta.json 'opus';
                 GPT-6.1 Sol + Ours <- sol_row.json, sol_rows/loop_mind.json; simulation-only rows of Astra, Sol, Gemini <- <k>_simonly_row.json, <k>_simonly_mind.json, gains checked against test300_pair_ci.json (D-495); Gemini 4 Argon + Ours Pass / Unmeas. / Calls <- gemini_rows/loop_summary_final.json, the rest in progress
  Trained policy Qwen3.5-27B, SFT; + VLM filter [NEWTON] (cited in the row); + Ours (measurement filtering)  <- exp/results/EXP-057/readout_20261103
                 (tab4_27B.json, indep_27B.json, unseen_27B.json); ours = EXP-045 R2: Hard and its gain <- tab4_delta.json 'r2', the rest
                 in progress (D-329); VLM-filter Unseen in progress (D-341); its Hard = EXP-092, same candidates as R2 (D-498)
Gains: \\G{delta} after Unseen / Hard / Pass / Indep. cells, = printed value minus the same planner's simulation-only row (27B: the VLM filter row, as in its Verified and Pass columns),
from readouts/readouts/tab4_delta/tab4_delta.json (D-333, /). A gain whose interval spans 0 prints grey (\\Gg, D-414). Missing cells: \\NA (not reported); from W185 the frontier Unseen cells are filled (EXP-105), so \\NA prints only if the NEWTON row's pending cells use it.
One marker for our rows (the light tint; no bold, no '(ours)').
History: the W95 version of this script (bars, ceilings, checker column) is in git before W103; W103 A2 = notes/figboard_20261103/src/
make_main_compact_w103.py. (11-04)
"""
import json, os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO = os.path.join(ROOT, "..")
SRC = os.path.join(ROOT, "tables/gen/main_rows.tex")
HARD_JSON = os.path.join(ROOT, "tables/gen/hard76_paper.json")
DELTA = os.path.join(REPO, "readouts/readouts/tab4_delta/tab4_delta.json")
E7G = os.path.join(REPO, "exp/results/EXP-007g")
E57 = os.path.join(REPO, "exp/results/EXP-057/readout_20261103")
E_JSON = os.path.join(ROOT, "tables/gen/pass_e_paper.json")
TA = os.path.join(REPO, "readouts/tab4/tab4_e_TAprime.json")
# D-661 + add. 1 (the authors, 11-10): research's re-judging of every row of Tab. 4 from the stored per-task records
# (readouts/tab4_floor_ceiling/agg.py). Read here for the Unmeas. column and for one Unseen cell, see main.
AGG = os.path.join(REPO, "readouts/tab4_floor_ceiling/out/agg.json")
# D-661 option B: printed column order. cells() and tr() below keep building [Unseen, Hard, Verified, Pass, Indep., Unmeas., Calls]; block() permutes.
COLS_BUILT = ["Unseen", "Hard", "Verified", "Test", "Indep.", "Unmeas.", "Calls"]  # D-665 tab4: Test = the former Pass (pass % on the test split, our measurer)
COLS_PRINTED = ["Indep.", "Verified", "Test", "Unseen", "Hard", "Unmeas.", "Calls"]  # D-665 tab4: Outside the loop (Indep., Verified), Our measurer (Test, Unseen, Hard)
ORDER = [COLS_BUILT.index(c) for c in COLS_PRINTED]
# W158 (D-594 add. 1, 11-07): EXP-106 zero-GPU cells; printed half-up (D-313), no gain printed (spec sec. 2.8)
E106 = os.path.join(REPO, "exp/results/EXP-106/cell_values.json")
OUT = os.path.join(ROOT, "tables/gen/main_compact.tex")
OUT_TRAIN = os.path.join(ROOT, "tables/gen/main_train.tex")  # D-665 tab4: the four 27B rows, for supp. tab:s-train-rows
NA = r"\NA"
NAP = r"\NA"  # W225 (D-585 add. 70): prints the same grey dash as \NA; until W223b it was \NAp, a grey N/A. n/a = cannot be measured / outside the row's task set: video-only Verified (no simulation program), 100-task subset Unseen / Hard (rows defined on 100 test tasks only). VideoCoCo and PhysAgent Verified are n/a too: no checkable simulation program in our format (the authors, 11-08, D-593 add. 3). Measurable but not reported stays \NA. W185: of the subset rows, only the NEWTON loop (EXP-108g in preparation) still prints n/a in Unseen / Hard; VideoCoCo and PhysAgent have both cells (EXP-109). 11-07 corrected list, 11-07, 11-09
p1 = lambda x: "%.1f" % (100 * x)


def strip(c):
    c = re.sub(r"\\textcolor\{\w+\}\{\\rule\{[^}]*\}\{[^}]*\}\}\\ ", "", c.strip())
    for m in ("pvUB", "second", "best"):
        c = re.sub(r"\\%s\{([^{}]*)\}" % m, r"\1", c)
    return c.replace("\\quad ", "").strip()


def main_rows():
    blocks = dict(re.findall(r"\\gdef\\(\w+)\{%\n(.*?)\n\}", open(SRC).read(), re.S))
    rows = lambda name: [[strip(c) for c in r.split("&")] for r in blocks[name].split("\\\\") if r.strip()]
    R = {}
    R["t2v1"], R["t2v_vlm"], R["t2v_wmr"], R["ctl1"] = rows("MainRowsNoAgentInd")
    R["sim"], = rows("MainRowSimOnlyInd")
    R["rec"], = rows("MainRowReconLockedInd")
    assert R["rec"][0] == "Reconciliation" and R["rec"][8] == "86.0" and R["ctl1"][8] == "49.4", (R["rec"], R["ctl1"])
    na = lambda x: NA if x in ("--", "n/a", "") else x
    # [Unseen 300, Pass, Indep., Unmeas., Calls]
    return {k: [na(r[13]), r[8], na(r[11]), r[9], r[10]] for k, r in R.items()}


def frontier():
    a = json.load(open(os.path.join(E7G, "astra_row.json")))
    m, i = a["m014"], a["m_ind"]
    assert (m["pass"], m["delivered"], a["tasks"], i["tasks"]) == (283, 300, 300, 240), (m["pass"], i["tasks"])
    unm = re.search(r"\{'pass': 283\} unmeas (\d+) of 300", open(os.path.join(E7G, "astra_unmeas.txt")).read()).group(1)
    L = json.load(open(os.path.join(E7G, "opus_locked_row.json")))
    M = json.load(open(os.path.join(E7G, "opus_mind_row.json")))
    S = json.load(open(os.path.join(E7G, "opus_simonly_row.json")))
    assert L["tasks"] == 300 and L["m014"]["pass"] == 296 and S["lost_as_failure_300"]["pass"] == 243 and S["rule_c"]["n"] == 300 and M["locked"]["unmeasurable_fail_240"] == 0.8375 and M["simonly"]["unmeasurable_fail_240"] == 0.6667
    return {
        # loop rows: Pass over 300 (lost = fail), Indep. over 240 with unmeasurable = fail, Unmeas. = not delivered + delivered with a
        # quantity unmeasurable over 300, Calls = mean over the row's episodes
        "astra": [NA, "%.1f" % (100 * m["rate"]), p1(i["astra_pass_mind_unmeasurable_fail"]), "%.1f" % (100 * int(unm) / 300), "%.2f" % m["mean_calls"]],
        "opus": [NA, p1(L["m014"]["rate"]), p1(M["locked"]["unmeasurable_fail_240"]),
                 "%.1f" % (100 * (L["m014"]["not_delivered"] + L["m014"]["unmeasurable_delivered"]) / 300), "%.2f" % L["m014"]["mean_calls"]],
        # simulation-only: the 5 lost clips were re-rendered (D-424, sha-equal, exp/results/EXP-007g/lost_rerender_summary.md); 243 / 300, 160 / 240 (= main_full.tex)
        "opus_sim": [NA, p1(S["lost_as_failure_300"]["rate"]), p1(M["simonly"]["unmeasurable_fail_240"]),
                     "%.1f" % (100 * S["rule_c"]["unmeasurable"] / 300), "%.2f" % S["rule_c"]["mean_calls"]]}


def main():
    MR, FR = main_rows(), frontier()
    H = json.load(open(HARD_JSON))
    D = json.load(open(DELTA))
    E = json.load(open(E_JSON))
    TA_ = json.load(open(TA))
    GM = json.load(open(os.path.join(E7G, "gemini_rows/loop_summary_final.json")))["test300"]
    assert (GM["n"], GM["passed"], GM["not_delivered"], GM["unmeas"]) == (300, 298, 0, 0), GM
    T = TA_["training_27B_test300"]["rows"]
    G397 = TA_["group_397B"]["test300"]
    assert D["rec"]["pass"]["row"] == MR["rec"][1] and D["rec"]["indep"]["row"] == MR["rec"][2] and D["rec"]["hard"]["row"] == H["rec"] and D["rec"]["hard"]["ref_value"] == H["sim"]
    # Opus gains (D-424): printed differences (D-333), not tab4_delta.json, whose opus entries predate the re-render; blue because both paired intervals exclude 0
    OS, OM = json.load(open(os.path.join(E7G, "opus_simonly_row.json"))), json.load(open(os.path.join(E7G, "opus_mind_row.json")))
    assert OS["locked_minus_simonly_same_tasks"]["ci95"][0] > 0 and OM["pair_locked_minus_simonly_unmeasurable_fail_240"]["ci95"][0] > 0
    opus_gain = lambda i: r"\G{%.1f}" % (float(FR["opus"][i]) - float(FR["opus_sim"][i]))
    GMI = json.load(open(os.path.join(E7G, "gemini_rows/loop_mind.json")))
    assert (GMI["tasks"], GMI["n_pass_240"]) == (240, 198), GMI
    # Sol + Ours, test 300 (recomputed by the authors and 11-05): 279 / 300, all delivered and gated; 198 / 240 with unmeasurable = fail
    SOL = json.load(open(os.path.join(E7G, "sol_row.json")))
    assert (SOL["tasks"], SOL["m014"]["pass"], SOL["m014"]["delivered"], SOL["m014"]["not_delivered"]) == (300, 279, 300, []), SOL["m014"]
    SOI = json.load(open(os.path.join(E7G, "sol_rows/loop_mind.json")))
    assert (SOI["tasks"], SOI["n_pass_240"]) == (240, 198), SOI
    SOT = [json.loads(l) for l in open(os.path.join(E7G, "sol_rows/per_task_final.jsonl"))]
    assert (len(SOT), sum(r["delivered"] for r in SOT), sum(r["gate_pass"] for r in SOT), sum(r["m014_pass"] for r in SOT)) == (300, 300, 300, 279)
    assert D["r2"]["hard"]["ref_value"] == H["t2v1"] == "0.0"
    assert (E["rec"], E["sim"]) == ("%.1f" % G397["recon_e"], "%.1f" % G397["sim_only_e"]) and G397["grey"]
    assert "%.1f" % (float(E["rec"]) - float(E["sim"])) == "%.1f" % G397["delta"]

    from decimal import Decimal, ROUND_HALF_UP
    C106 = json.load(open(E106))

    def cv(k):
        c = C106[k]
        assert c["printed"] == str((Decimal(repr(c["value"])) * 100).quantize(Decimal("0.1"), ROUND_HALF_UP)), (k, c)
        return c["printed"]
    assert (MR["t2v1"][2], MR["t2v_vlm"][2], MR["t2v_wmr"][2]) == (NA,) * 3 and MR["t2v1"][0] == cv("1_t2v_unseen") and MR["t2v_wmr"][0] == cv("2_t2v_wmreward_unseen") and MR["ctl1"][0] == "49.7"  # EXP-106 cells 1, 2, 5, now also in the full table (W179)
    t2v1 = [cv("1_t2v_unseen"), MR["t2v1"][1], cv("6_t2v_indep")] + MR["t2v1"][3:]
    t2v_vlm = MR["t2v_vlm"][:2] + [cv("7_t2v_vlmjudge_indep")] + MR["t2v_vlm"][3:]
    t2v_wmr = [cv("2_t2v_wmreward_unseen"), MR["t2v_wmr"][1], cv("8_t2v_wmreward_indep")] + MR["t2v_wmr"][3:]
    assert C106["4_t2v_veriphy_hard"]["num"] == 0 and C106["9_397b_ours_subset_verified"]["num"] == 54 and abs(C106["3_t2v_veriphy_unseen"]["num"] - 1.7261904762) < 1e-9 and C106["3_t2v_veriphy_unseen"]["den"] == 300
    Gb = lambda x: r"\G{%s}" % x
    Gy = lambda x: r"\Gg{%s}" % x
    gd = lambda row, col: (Gy if D[row][col]["grey"] else Gb)(D[row][col]["delta"])  # blue if the interval excludes 0, grey otherwise (D-414)
    # Unseen gains (D-414, the authors, 11-05): reconciliation = printed difference (D-333); 27B = paired on 299 common tasks, as in its Pass column
    assert (D["rec"]["unseen"]["row"], D["rec"]["unseen"]["ref_value"]) == (MR["rec"][0], MR["sim"][0])
    assert (D["r2"]["unseen"]["row"], D["r2"]["unseen"]["ref_value"]) == ("%.1f" % T["r2"]["unseen_m014"], "%.1f" % T["vlm"]["unseen_m014"])

    # header of tables/main_results.tex (hand-written) against the printed order: a mismatch would still compile
    HEAD = [l for l in open(os.path.join(ROOT, "tables/main_results.tex")).read().split("\n") if l.lstrip().startswith("& Method &")]
    assert len(HEAD) == 1 and re.findall(r"\\multicolumn\{1\}\{c\}\{([A-Za-z.]+)", HEAD[0]) == COLS_PRINTED, "Tab. 4: header of tables/main_results.tex and the body's column order disagree"
    HEADS = [l for l in open(os.path.join(ROOT, "tables/s_train_rows.tex")).read().split("\n") if l.lstrip().startswith("& Method &")]
    assert len(HEADS) == 1 and re.findall(r"\\multicolumn\{1\}\{c\}\{([A-Za-z.]+)", HEADS[0]) == COLS_PRINTED, "supp. tab:s-train-rows: header of tables/s_train_rows.tex and the body's column order disagree"
    PRINTED_UNMEAS = []

    def cells(c, hard, e=NA, gh=Gb(""), ge=Gb(""), gp=Gb(""), gi=Gb(""), gu=Gb("")):
        # c = [Unseen, Pass, Indep., Unmeas., Calls]; printed Unseen, Hard, Verified, Pass, Indep., Unmeas., Calls
        return [c[0] + gu, hard + gh, e + ge, c[1] + gp, c[2] + gi, c[3], c[4]]

    def block(label, rows, tall=False):
        # rotated group label on the block's last row (multirow -n); our rows: light tint (\ourrow), label cell kept white
        out, n = [], len(rows)
        for i, (name, cl, ours) in enumerate(rows):
            assert len(cl) == len(ORDER), (name, cl)
            cl = [cl[j] for j in ORDER]  # D-661 option B: printed order
            PRINTED_UNMEAS.append((name, cl[COLS_PRINTED.index("Unmeas.")]))
            wc = r"\cellcolor{white}" if ours else ""
            st = r"\gstrut" if tall else ""
            lab = (r"\multirow{-%d}[%s]{*}{\rotlab{%s}}" % (n, ("tb%d" % (2 * n)) if tall else "0", label)) if i == n - 1 and n > 1 else ""
            out.append("    " + (r"\ourrow " if ours else "") + wc + st + lab + " & " + name + " & " + " & ".join(cl) + r" \\")
        return out

    # Frontier Hard cells: D-400 add. 1 (exp/results/EXP-007g/h76/, recheck readouts/h76/recheck_h76.json), m0.1.4, denominator 76; gains = printed differences (D-333)
    # Frontier simulation-only rows, test 300 (D-332, D-495, recomputed by the authors): Pass, Unmeas. (Opus rule), Calls <- <k>_simonly_row.json rule_c; Indep. over 240, unmeasurable = fail <- <k>_simonly_mind.json
    PC = json.load(open(os.path.join(E7G, "test300_pair_ci.json")))["families"]
    # W159 (D-586 add. 1, D-593: the authors, fill the main table; 11-07): Opus Verified 247 / 300 and 262 / 300 after the 5 unread clips were
    # measured; gain +5.0 [+0.0, +10.0] prints grey (an endpoint at 0 counts as including 0, D-587)
    O586 = open(os.path.join(REPO, "readouts/readouts/e083_frontier_align/opus_read_d586.out")).read()
    assert "locked (+Ours): 262/300 = 87.3; unread []" in O586 and "sim-only, 0 unread as fail: 247/300 = 82.3; +Ours - sim-only +5.0 [+0.0, +10.0]" in O586
    OV = {"sim": "%.1f" % (100 * 247 / 300), "ours": "%.1f" % (100 * 262 / 300), "gain": "%.1f" % (100 * (262 - 247) / 300)}
    assert OV == {"sim": "82.3", "ours": "87.3", "gain": "5.0"}, OV

    def sim_row(k, n_pass, n_ind, n_unm):
        r, m = json.load(open(os.path.join(E7G, k + "_simonly_row.json")))["rule_c"], json.load(open(os.path.join(E7G, k + "_simonly_mind.json")))
        assert (r["n"], r["pass"], r["not_delivered"], r["unmeasurable"], m["n"], m["pass"]) == (300, n_pass, 0, n_unm, 240, n_ind), (k, r["pass"], r["unmeasurable"], m["pass"])
        assert (PC[k]["simonly_pass"], PC[k]["n"], PC[k]["indep"]["simonly_pass"], PC[k]["indep"]["n"]) == (n_pass, 300, n_ind, 240), k
        return [NA, "%.1f" % (100 * n_pass / 300), "%.1f" % (100 * n_ind / 240), "%.1f" % (100 * n_unm / 300), "%.2f" % r["mean_calls"]]

    def loop_gain(k, loop, sim):
        # [Pass, Indep.] gains of the loop row: printed differences (D-333), which must agree with the paired difference; test300_pair_ci.json decides blue or grey (D-414)
        out = []
        for i, c in ((1, PC[k]), (2, PC[k]["indep"])):
            d = float(loop[i]) - float(sim[i])
            assert abs(d - 100 * c["diff"]) <= 0.1 + 1e-9 and c["excludes_zero"] == (c["ci95"][0] > 0 or c["ci95"][1] < 0), (k, d, c["diff"], c["ci95"])
            out.append((Gb if c["excludes_zero"] else Gy)("%.1f" % d))
        return out

    ours = r"\quad + Ours"
    # W161 (D-598, 11-07): Verified of the Astra / Sol / Gemini rows and Indep. of the 27B rows (240 single-event tasks x 3 seeds),
    # readouts/readouts/e083_frontier_align/read_12cell.out.json; gains = printed differences (D-333), grey if the paired interval
    # includes 0 (an endpoint at 0 counts, D-587); 27B gains over the VLM filter row, as in its Verified and Pass columns
    J12 = json.load(open(os.path.join(REPO, "readouts/readouts/e083_frontier_align/read_12cell.out.json")))
    col = lambda ci: Gy if ci[0] <= 0 <= ci[1] else Gb
    FV = {}
    for k, sim_n, ours_n in (("astra", 241, 283), ("sol", 238, 279), ("gemini", 244, 298)):
        a = J12["A_verified"][k]
        assert (a["simonly"]["tab4_pass"], a["ours"]["tab4_pass"], a["simonly"]["unmatched"], a["ours"]["unmatched"]) == (sim_n, ours_n, [], []), k
        sv, ov = "%.1f" % float(a["simonly"]["printed"]), "%.1f" % float(a["ours"]["printed"])
        g = "%.1f" % (float(ov) - float(sv))
        assert g == "%.1f" % float(a["gain"]["printed"]) and a["gain"]["grey"] == (col(a["gain"]["ci95_pts"]) is Gy), (k, g, a["gain"])
        FV[k] = (sv, ov, col(a["gain"]["ci95_pts"])(g))
    assert [FV[k][2] for k in ("astra", "sol", "gemini")] == [r"\G{5.0}", r"\Gg{4.6}", r"\G{7.7}"], FV
    B = J12["B_indep"]
    IND27 = {}
    for k in ("start", "vlm", "sim", "r2"):
        assert B[k]["tab4_verified_reproduced"] == "%.1f" % T[k]["pass_e"], k
        v = "%.1f" % float(B[k]["printed"])
        if k in ("sim", "r2"):
            gv = B[k]["gain_vs_vlm"]
            g = "%.1f" % (float(v) - float(B["vlm"]["printed"]))
            assert g == "%.1f" % float(gv["printed"]), (k, g)
            IND27[k] = v + col(gv["ci95_pts"])(g)
        else:
            IND27[k] = v + Gb("")
    assert IND27 == {"start": r"67.6\G{}", "vlm": r"66.7\G{}", "sim": r"72.4\G{5.7}", "r2": r"68.1\Gg{1.4}"}, IND27
    # D-661 add. 1 (11-10, readouts/tab4_floor_ceiling/out/DISCREPANCIES.md sec. 2): Unmeas. = tasks with no measurable video, whatever the gate
    # says (no clip, or a delivered clip with a primary quantity not ok), as the T2V, controlled-render and external rows always were and as tab:s-main-full's caption and
    # tab:s-unmeas say. The 27B rows of tab4_e_TAprime.json and two simulation-only rows counted only clips that pass the gate; their cells now come from agg.json.
    AG = json.load(open(AGG)); REP, ST1 = AG["reproduction"], AG["step1"]
    UNM27 = {}
    for k, a, old, new in (("start", "q27_sft", "8.5", "9.8"), ("vlm", "q27_vlm", "3.7", "4.5"), ("sim", "q27_sim", "4.7", "4.9"), ("r2", "q27_r2", "3.9", "4.4")):
        r = REP[a + "__test300"]
        assert ("%.1f" % T[k]["unmeas"], r["unmeas_gated_rule"], r["unmeas_x"]) == (old, old, new), (k, T[k]["unmeas"], r["unmeas_gated_rule"], r["unmeas_x"])
        UNM27[k] = r["unmeas_x"]
    # the supplement's 27B table (hand-written): the first two of these rows and the policy trained on the main pool (D-661 add. 2)
    S27 = open(os.path.join(ROOT, "supp.tex")).read()
    rt = REP["q27_trained__test300"]; assert (rt["unmeas_gated_rule"], rt["unmeas_x"]) == ("6.6", "7.3"), rt
    assert "Fine-tuned start & 75.4 & 67.6 & %s & 2.69" % UNM27["start"] in S27 and "Filter: VLM judge & 72.3 & 66.7 & %s & 3.03" % UNM27["vlm"] in S27 and "Filter: measured video, main pool & 84.2 & 72.9 & %s & 2.44" % rt["unmeas_x"] in S27, "supp.tex tab:s-27b-test: Unmeas. column"
    # D-661 add. 1 (DISCREPANCIES.md sec. 1): 27B '+ Ours, meas. filter', Unseen = 251 / 299 (one task without a clip dropped) = 83.946 -> 83.9, rounded once from the integers.
    # tab4_e_TAprime.json and tab4_delta.json keep 84.0 (0.8395 stored at four decimals, then rounded again); research leaves both files as they are, so the two asserts
    # above still compare 84.0 with 84.0. The gain 5.4 (paired mean 16 / 299 = 5.35, grey) is right and stays.
    s1 = ST1["q27_r2__unseen300"]
    U27R2 = str((Decimal(251) * 100 / Decimal(299)).quantize(Decimal("0.1"), ROUND_HALF_UP))
    assert (s1["pass"]["n"], s1["N"]) == (251, 299) and REP["q27_r2__unseen300"]["rejudged_x1"] == U27R2 == "83.9" and "%.1f" % T["r2"]["unseen_m014"] == "84.0", (s1, U27R2)
    T["r2"]["unseen_m014"] = float(U27R2)
    tr = lambda k, hard, ge=Gb(""), gp=Gb(""), gu=Gb(""), gh=Gb(""): [(("%.1f" % T[k]["unseen_m014"]) if T[k]["unseen_m014"] is not None else NA) + gu, hard + gh, "%.1f" % T[k]["pass_e"] + ge,
                                                "%.1f" % T[k]["pass_m014"] + gp, IND27[k], UNM27[k], "%.2f" % T[k]["calls"]]
    body = block("Video only", [
        ("T2V", cells(t2v1, H["t2v1"], NAP), False),
        ("T2V + VLM judge", cells(t2v_vlm, H["t2v_vlm"], NAP), False),
        ("T2V + WMReward", cells(t2v_wmr, H["t2v_wmr"], NAP), False),
        # D-412 add. 1 (EXP-082b, same draw stream as the T2V rows): Pass 1.14, Indep. 1.1, Unmeas. 81.85, Calls 8.00; Unseen, Hard, Verified not run; no gain (11-05)
        # Hard 0.0 = EXP-106 cell 4 (none of the 608 T2V Hard candidates passes, so any pick fails; W158)
        # Unseen 0.6 = EXP-106 cell 3 (VeriPhy pick over the full 8-candidate pool, 1.726 / 300 = 0.575 %, m0.1.4 + g0.1, D-617; no gain, spec sec. 2.8; 11-08)
        (r"T2V + VeriPhy~\cite{veriphy}", cells([cv("3_t2v_veriphy_unseen"), "1.1", "1.1", "81.9", "8.00"], cv("4_t2v_veriphy_hard"), NAP), False),
        ("Controlled render", cells(MR["ctl1"], H["ctl1"], E["ctl1"]), False)])
    # 100-task subset (D-454, the authors, 11-05; readouts/readouts/e078/read078_v1_out.txt, main reading v1b; recomputed by the authors, checked by the authors):
    # VideoCoCo 0 / 100, Indep. 1 / 80, Unmeas. 81 (no draft 12 + unmeasurable 69), one call; Reconciliation on the same tasks 87 / 100, 45 / 80, Unmeas. 1, 2.87 calls; half-up (D-313); no gain printed
    # W188: VideoCoCo and PhysAgent cells now come from the EXP-109b / EXP-109c merges (VC_SUB, PA_SUB below); the two old readouts stay asserted as the rows the reruns started from
    V78 = open(os.path.join(REPO, "readouts/readouts/e078/read078_v1_out.txt")).read()
    assert "MAIN v1b, no draft = fail: m0.1.4 n=100 Recon 87.0 V1 0.0 diff 87.0" in V78 and "m-ind n=80 Recon 56.2 V1 1.2 diff 55.0" in V78 and "('unmeasurable', 69), ('measure_fail', 15), ('draft_fail:draft_frames<100', 12)" in V78
    # PhysAgent + VLM judge (D-486 add. 1; EXP-081b P1-b8, main reading rs): 0 / 100, Indep. 1 / 80; Unmeas. 96 = 20 no clip + 76 unmeasurable (66 + 10 mask-rejected), as for VideoCoCo; Calls 640 / 100 (crashed tasks use none)
    P81 = open(os.path.join(REPO, "readouts/readouts/e081b/read081b_out.txt")).read()
    P81R = open(os.path.join(REPO, "exp/results/EXP-081b/readout.md")).read()
    assert "recon-b8/m014/rs: n=100 87 vs 0 (87.0 vs 0.0)" in P81 and "recon-b8/mind/rs: n=80 45 vs 1 (56.25 vs 1.25)" in P81 and "| P1-b8 | m0.1.4 | rs | 0 / 100 | 0 | 66 | 3 | 1 | 10 | 20 |" in P81R
    # W184 (D-650 + add. 1: the authors' call on the authors 11-09 19:51 'no N/A where a number can be run'; 11-10): VideoCoCo on all 300 Unseen and 76 hard tasks,
    # EXP-109 main reading (m0.1.4 + g0.1), 5 / 300 and 0 / 76, half-up (D-313), no gain printed. Verified and Indep. were not run there (spec); Pass, Indep., Unmeas., Calls stay the 100-task subset's.
    # Unmeas. 79.0 / 71.1 on these sets and their causes: supp. tab:s-unmeas-uh (tools/make_unmeas_uh.py).
    # W188 (EXP-109b, D-656 add. 30, 37; 11-11): tasks without a draft rerun and merged task by task (same shape as readvc.json); Pass 5 / 300 and 0 / 76 unchanged, Unmeas. 76.3 / 67.1
    VC = json.load(open(os.path.join(REPO, "readouts/readouts/post109/readvc_post109b.json")))
    vcp = lambda k, n: (lambda d: str((Decimal(d["pass_n"]) * 100 / Decimal(d["n"])).quantize(Decimal("0.1"), ROUND_HALF_UP)) if d["n"] == n else None)(VC[k])
    VCU, VCH = vcp("unseen300", 300), vcp("hard76", 76)
    assert (VCU, VCH, VC["unseen300"]["pass_n"], VC["hard76"]["pass_n"]) == ("1.7", "0.0", 5, 0), (VCU, VCH)
    # W185 (D-651, the authors' call on D-338; D-645 readout, 11-10): NEWTON's public inference loop with open components on the same 100 tasks (EXP-108, one seed).
    # Pass 8 / 100, Indep. 8 / 80, Unmeas. 68 = 27 no video + 41 unmeasurable, Calls 2.25 (text-only baseline counts one call; tasks without a video count 1). Verified: no program in our task format.
    # Unseen, Hard: the authors 11-10 answered, the two cells are to be run (D-651 add. 1); EXP-108g is in preparation. Until its readout both cells print the pending mark set on the next line
    # (--: 11-10; the caption keeps its key for --). After the readout, read the two cells from the EXP-108g readout here, with asserts, as VCU, VCH above.
    NWU, NWH = NA, NA
    # W188e (D-651 add. 24, 11-11): EXP-108g Hard read, 0 / 76 (m0.1.4 + g0.1); the Hard cell prints it, grey like the other baselines' 0.0. Unseen keeps the pending mark until its full run is read;
    # Unmeas. 68.0 and Calls 2.25 stay the subset's. Supplement facts: 31 tasks without a video (condition check rejected all 14 turns; 1 call each), 35 unmeasurable + 10 outside the tolerance of the other 45 videos,
    # Unmeas. 66 / 76 = 86.8, Calls 178 / 76 = 2.34 (text-only baseline counted), 40 tasks with a run voided and rerun after a failure of our machines
    R108G = json.load(open(os.path.join(REPO, "readouts/readouts/e108g/read108g_hard76.json")))
    assert (R108G["split"], R108G["N"], R108G["selftest"], R108G["pass"]["n"], R108G["pass"]["k"], R108G["pass"]["rate_half_up"]) == ("hard76", 76, False, 76, 0, "0.0"), R108G["pass"]
    NWH = R108G["pass"]["rate_half_up"]
    G8 = R108G["status_m014"]; G8nc = [t for t in R108G["per_task"].values() if not t["clip"]]
    assert G8 == {"unmeasurable": 35, "measure_fail": 10, "no_clip": 31} and len(G8nc) == 31 and all(t["turns"] == 14 and t["calls"] == 1 and t["no_clip_reason"] == "best_video_empty" for t in G8nc), G8
    G8calls = "%.2f" % R108G["loop"]["calls_mean"]
    assert (R108G["unmeas"]["k"], R108G["unmeas"]["rate_half_up"], R108G["loop"]["calls_total_counted"], G8calls, len(R108G["reruns"]["union"])) == (66, "86.8", 178, "2.34", 40), R108G["unmeas"]
    SG = open(os.path.join(ROOT, "supp.tex")).read()
    for sent in ("the loop also runs with the same settings on all %d hard tasks, which we score with our measurer only. It passes none of them." % R108G["N"],
                 "On %d of these tasks, its condition check rejected all 14 turns, so no video was generated" % G8["no_clip"],
                 "Of the other %d videos, our measurer cannot read %d, and %d are measured but outside the tolerance; in all, %s\\%% of the hard tasks are unmeasurable." % (G8["unmeasurable"] + G8["measure_fail"], G8["unmeasurable"], G8["measure_fail"], R108G["unmeas"]["rate_half_up"]),
                 "The loop uses %s generator calls per task on average there" % G8calls,
                 "every run that a failure of our machines interrupted (%d tasks)." % len(R108G["reruns"]["union"])):
        assert SG.count(sent) == 1, ("supp.tex NEWTON Hard sentence (W188e)", sent)
    R108 = json.load(open(os.path.join(REPO, "readouts/readouts/e108/read108_rerun3.json")))  # W194 (D-651 add. 35): three voided runs re-read; was read108.json
    hu1 = lambda num, den: str((Decimal(num) * 100 / Decimal(den)).quantize(Decimal("0.1"), ROUND_HALF_UP))
    NWm, NWi, NWs = R108["recon-newton/m014"], R108["recon-newton/mind"], R108["status_m014"]
    assert (NWm["n"], NWm["b_n"], NWm["a_n"], NWi["n"], NWi["b_n"], NWi["a_n"]) == (100, 7, 87, 80, 7, 45), (NWm, NWi)
    assert sum(NWs.values()) == 100 and sum(R108["unmeas_m014"].values()) == NWs["unmeasurable"] + NWs["no_clip"] == 69
    NW = {"pass": hu1(NWm["b_n"], 100), "indep": hu1(NWi["b_n"], 80), "unmeas": hu1(NWs["unmeasurable"] + NWs["no_clip"], 100), "calls": "%.2f" % R108["calls_mean_all_incl_nofit"]}  # 223 calls on 100 tasks: the stopped task used two (D-651 add. 33)
    assert NW == {"pass": "7.0", "indep": "8.8", "unmeas": "69.0", "calls": "2.23"}, NW
    # supp. tab:s-unmeas (hand-written) must carry the same NEWTON column: categories of read108.json, total = this row's Unmeas.
    SU = open(os.path.join(ROOT, "tables/s_unmeas.tex")).read()
    su_cell = lambda label, col=3: re.search(r"^\s*%s((?: & [^&\\]+)+) \\\\" % re.escape(label), SU, re.M).group(1).split(" & ")[col]  # col 1 VideoCoCo, 2 PhysAgent, 3 NEWTON loop
    su_col = lambda label: int(su_cell(label))
    U108 = R108["unmeas_m014"]
    assert [su_col(l) for l in ("No video produced", "Requested objects not found", "Camera moves", "Object lost while tracking", "Requested event does not occur", "Event cut off or too short to read", "Motion does not follow the event's law", "Total unmeasurable")] == [
        U108["no_clip:best_video_empty"] + U108["no_clip:nofit_wallclock"], U108.get("object_not_found", 0), U108["camera_moves"], U108["object_lost"], U108["event_absent"], U108["event_too_short"], U108["motion_law_misfit"], 69], "tables/s_unmeas.tex NEWTON column"
    # last row of that column: unmeasurable videos out of delivered videos = status_m014 unmeasurable / (100 - no_clip)
    assert (NWs["unmeasurable"], 100 - NWs["no_clip"]) == (40, 71) and su_cell("Before any measurement reaches the agent") == "%d / %d" % (NWs["unmeasurable"], 100 - NWs["no_clip"]), "tables/s_unmeas.tex NEWTON column, last row"
    # supp. sentence 'The loop used 9.15 turns on average and stopped early on 51\% of the tasks.': the loop statistics line of read108_out.txt (trace-based, all 100 tasks); its Calls mean is this row's Calls
    L108 = re.search(r"all tasks with a trace \(n=99\): Calls mean ([\d.]+), turns mean ([\d.]+), stopped early ([\d.]+)%", open(os.path.join(REPO, "readouts/readouts/e108/read108_rerun3_out.txt")).read()).groups()
    assert L108 == ("2.232", "9.22", "50.5") and abs(float(L108[0]) - R108["calls_mean_all"]) < 5e-4, L108  # the 99 tasks that finished
    assert "The loop used %s turns on average and stopped early on %s\\%% of the 99 tasks that finished." % (L108[1], Decimal(L108[2]).quantize(Decimal("1"), ROUND_HALF_UP)) in open(os.path.join(ROOT, "supp.tex")).read(), "supp.tex NEWTON loop statistics sentence (apply 'supp' with 'gen')"
    # W185 (D-650 add. 3, the authors' call, 11-10): VideoCoCo Calls = mean generator calls actually made, as for PhysAgent; it was 0.88 (12 of its 100 tasks had no draft and called no generator)
    # W188 (EXP-109b, D-656 add. 30, 37; 11-11 PAPER_CHANGES_post109.md sec. 1): those 12 tasks rerun with the wrapper's repair limit raised from 2 to 8; all 100 have a draft now.
    # Merged row (the 12 rerun tasks replace their old rows): Pass 0 / 100, Indep. 1 / 80, Unmeas. 78 / 100, Calls 1.00.
    R9B = json.load(open(os.path.join(REPO, "readouts/readouts/e109b/read109b_subset100.json")))["merged"]
    assert (R9B["n"], R9B["pass_n"], R9B["indep_n_tasks"], R9B["indep_pass_n"], R9B["unmeas_n"], R9B["calls_mean"]) == (100, 0, 80, 1, 78, 1.0), R9B
    VC_SUB = [hu1(R9B["pass_n"], 100), hu1(R9B["indep_pass_n"], 80), hu1(R9B["unmeas_n"], 100), "%.2f" % R9B["calls_mean"]]
    # PhysAgent (EXP-109c segment A, D-656 add. 31, 37): the 20 crashed tasks rerun, up to 3 attempts, 8 of them on a changed input image (4 subset); merged task by task:
    # Pass 0 / 100, Indep. 1 / 80, Unmeas. 95 = 6 no clip + 10 mask-rejected + 79 unmeasurable, Calls 752 / 100 = 7.52 (8 on every task with a clip)
    R9C = json.load(open(os.path.join(REPO, "readouts/readouts/e109c/read109c_subset100.json")))
    R9M = R9C["rows"]["main"]
    assert (R9M["n"], R9M["pass_n"], R9M["indep_n"], R9M["indep_pass_n"], R9M["unmeas_n"], R9M["calls_sum"]) == (100, 0, 80, 1, 95, 752) and R9M["unmeas_by"] == {"unmeasurable": 79, "mask_reject_clip": 10, "crash_noclip": 6}, R9M
    PA_SUB = [hu1(R9M["pass_n"], 100), hu1(R9M["indep_pass_n"], 80), hu1(R9M["unmeas_n"], 100), "%.2f" % (R9M["calls_sum"] / 100)]
    assert PA_SUB == [R9C["table4"]["Pass/Indep./Unmeas./Calls"][k] for k in ("pass_", "indep", "unmeas", "calls")], (PA_SUB, R9C["table4"])
    assert (VC_SUB, PA_SUB) == (["0.0", "1.3", "78.0", "1.00"], ["0.0", "1.3", "95.0", "7.52"]), (VC_SUB, PA_SUB)
    # supp. tab:s-unmeas (hand-written): its VideoCoCo and PhysAgent columns = the merged subset counts of post109_out.json (11-11), totals = these rows' Unmeas.
    P109 = json.load(open(os.path.join(REPO, "readouts/readouts/post109/post109_out.json")))["subset"]
    SU_ROWS = ["No video produced", "Delivered after its own mask check rejected the scene", "Requested objects not found", "Camera moves", "Object lost while tracking",
               "Requested event does not occur", "Event cut off or too short to read", "Motion does not follow the event's law"]
    for col, name, tot in ((1, "VideoCoCo", R9B["unmeas_n"]), (2, "PhysAgent", R9M["unmeas_n"])):
        cnt = P109[name]["new"]["table"]["counts"]
        assert [int(su_cell(l, col)) for l in SU_ROWS] == [cnt[l] for l in SU_ROWS] and int(su_cell("Total unmeasurable", col)) == sum(cnt.values()) == P109[name]["new"]["table"]["total"] == tot, ("tables/s_unmeas.tex column", name)
    # last row: unmeasurable videos out of delivered videos (no clip excluded): VideoCoCo 78 / 100, PhysAgent (95 - 6) / 94
    assert [su_cell("Before any measurement reaches the agent", c) for c in (1, 2)] == ["%d / %d" % (R9B["unmeas_n"], 100), "%d / %d" % (R9M["unmeas_n"] - 6, 94)] == ["78 / 100", "89 / 94"], "tables/s_unmeas.tex last row"
    # supp.: the one sentence on the repair limit that the EXP-109b spec asks for
    assert "We raised our wrapper's limit on repairs of a failing draft script from 2 to 8" in open(os.path.join(ROOT, "supp.tex")).read(), "supp.tex: VideoCoCo repair-limit sentence (W188)"
    # W185 (D-655, 11-10): PhysAgent on all 300 Unseen and 76 hard tasks, EXP-109 main reading (m0.1.4 + g0.1), 0 / 300 and 0 / 76, half-up (D-313), no gain printed.
    # Verified and Indep. were not run there; Pass, Indep., Unmeas., Calls stay the 100-task subset's. Unmeas. 94.0 / 97.4 and calls 7.52 / 8.00 on these sets: supplement (tools/make_unmeas_uh.py).
    # W188 (EXP-109c segment B, D-656 add. 36, 37): crashed tasks rerun and merged task by task (same shape as readpa.json); Pass 0 / 300 and 0 / 76 unchanged
    PA = json.load(open(os.path.join(REPO, "readouts/readouts/post109/readpa_post109c.json")))
    pap = lambda k, n: (lambda d: str((Decimal(d["pass_n"]) * 100 / Decimal(d["n"])).quantize(Decimal("0.1"), ROUND_HALF_UP)) if d["n"] == n else None)(PA[k])
    PAU, PAH = pap("unseen300", 300), pap("hard76", 76)
    assert (PAU, PAH, PA["unseen300"]["pass_n"], PA["hard76"]["pass_n"]) == ("0.0", "0.0", 0, 0), (PAU, PAH)
    body += [r"    \midrule"] + block(r"100-task\\subset", [
        (r"VideoCoCo~\cite{videococo}", cells([VCU] + VC_SUB, VCH, NAP), False),
        (r"PhysAgent~\cite{physagent} + VLM judge", cells([PAU] + PA_SUB, PAH, NAP), False),
        # Row label: the authors shortened it to "NEWTON" (2026-11-10; was "NEWTON public loop (open components)").
        # tables/gen/ is pushed from here and never pulled back, so his edit lives in this line; the text and the supplement still say what was run (public loop, open components).
        (r"NEWTON~\cite{newton}", cells([NWU, NW["pass"], NW["indep"], NW["unmeas"], NW["calls"]], NWH, NAP), False),
        ("Qwen3.5-397B + Ours", cells([MR["rec"][0], "87.0", "56.3", "1.0", "2.87"], H["rec"], cv("9_397b_ours_subset_verified")), True)])  # Unseen, Hard: the same agent and tasks as the Checker block (11-09) # Verified 54 / 100: EXP-106 cell 9 (W158)
    body += [r"    \midrule"] + block("Checker", [
        ("Qwen3.5-397B", cells(MR["sim"], H["sim"], E["sim"]), False),
        (ours, cells(MR["rec"], H["rec"], E["rec"], gd("rec", "hard"), Gy("%.1f" % G397["delta"]), gd("rec", "pass"), gd("rec", "indep"), gd("rec", "unseen")), True)], tall=True)
    S_A, S_S, S_G = sim_row("astra", 241, 157, 11), sim_row("sol", 238, 155, 9), sim_row("gemini", 244, 167, 17)
    # D-661 add. 1: Gemini simulation-only, Unmeas. 18 / 300 = 6.0 with the clip that both fails the gate and is unmeasurable (P3-test-0016); rule_c counts 17 (5.7)
    gs = ST1["gemini_sim__test300"]
    assert S_G[3] == REP["gemini_sim__test300"]["unmeas_gated_rule"] == "5.7" and gs["no_clip"]["n"] + gs["not_measurable"]["n"] == 18 and gs["N"] == 300 and REP["gemini_sim__test300"]["unmeas_x"] == "6.0"
    S_G[3] = REP["gemini_sim__test300"]["unmeas_x"]
    # Pass, Calls: sol_row.json; Indep.: sol_rows/loop_mind.json; Unmeas. 0 / 300: definition of astra_unmeas.txt on CK/EXP-007g/sol_rows/scores_rescore_20261105T1323Z.jsonl, every quantity of the selected 300 episodes status ok
    L_S = [NA, "%.1f" % (100 * SOL["m014"]["rate"]), p1(SOI["pass_mind_unmeasurable_fail_240"]), "0.0", "%.2f" % SOL["m014"]["mean_calls"]]
    # Pass, Unmeas., Calls: gemini_rows/loop_summary_final.json; Indep.: gemini_rows/loop_mind.json, 198 / 240 after the re-render (D-424)
    L_G = [NA, "%.1f" % (100 * GM["pass_rate"]), p1(GMI["pass_mind_unmeasurable_fail_240"]), "%.1f" % (100 * GM["unmeas_rate"]), "%.2f" % GM["mean_calls"]]
    # W185 (EXP-105; D-639, D-647, D-654; 11-10): Unseen for the four frontier planners, all 300 sealed tasks, m0.1.4 + g0.1, b = 8, read once.
    # Gain = printed difference (D-333); the four paired intervals exclude 0, so the gains print blue. Opus: read105_opus_main.json, never the *_INVALID_* file.
    E105 = os.path.join(REPO, "readouts/readouts/e105")
    U105 = {k: json.load(open(os.path.join(E105, f)))[k] for k, f in (("astra", "read105_astra.json"), ("sol", "read105_sol.json"), ("opus", "read105_opus_main.json"), ("gemini", "read105_gemini.json"))}
    hu300 = lambda n: str((Decimal(n) * 100 / Decimal(300)).quantize(Decimal("0.1"), ROUND_HALF_UP))
    for k, (ns, nl, s, l, g) in {"astra": (232, 279, "77.3", "93.0", "15.7"), "sol": (224, 276, "74.7", "92.0", "17.3"), "opus": (236, 296, "78.7", "98.7", "20.0"), "gemini": (245, 300, "81.7", "100.0", "18.3")}.items():
        u = U105[k]
        assert (u["simonly"]["pass"], u["loop"]["pass"], u["simonly"]["printed"], u["loop"]["printed"], u["gain_printed"], u["grey"]) == (ns, nl, s, l, g, False), (k, u)
        assert (hu300(ns), hu300(nl)) == (s, l) and "%.1f" % (float(l) - float(s)) == g and u["ci95_pts"][0] > 0, (k, u["ci95_pts"])
    S_A[0], S_S[0], FR["opus_sim"][0], S_G[0] = (U105[k]["simonly"]["printed"] for k in ("astra", "sol", "opus", "gemini"))
    FR["astra"][0], L_S[0], FR["opus"][0], L_G[0] = (U105[k]["loop"]["printed"] for k in ("astra", "sol", "opus", "gemini"))
    UG = {k: Gb(U105[k]["gain_printed"]) for k in U105}
    # supp. sentence on the Unseen calls of these rows (they are not in Tab. 4, whose Calls column is the test split)
    c2 = lambda arm: sorted(Decimal(repr(U105[k][arm]["mean_calls"])).quantize(Decimal("0.01"), ROUND_HALF_UP) for k in U105)
    assert "On Unseen, with reconciliation they use %s to %s generator calls per task on average, against %s to %s for the simulation-only rows." % (c2("loop")[0], c2("loop")[-1], c2("simonly")[0], c2("simonly")[-1]) in open(os.path.join(ROOT, "supp.tex")).read(), "supp.tex frontier Unseen calls sentence (apply 'front' in full)"
    # main text, Sec. 4.2 (layout round 3, 2026-11-10; wording, after): the four gains on Unseen, and 'fewer than two generator calls ... instead of about eight',
    # which has to hold on Unseen (c2 above) and on the test split (Tab. 4's Calls column), because the sentence refers to Tab. 4
    gU = sorted(Decimal(U105[k]["gain_printed"]) for k in U105)
    assert "On Unseen, under our measurer, reconciliation adds %s to %s points for each of the four frontier planners (\\cref{tab:main}), with fewer than two generator calls per task on average instead of about eight." % (gU[0], gU[-1]) in open(os.path.join(ROOT, "sec/4_experiments.tex")).read(), "Sec. 4.2: the sentence on the four frontier planners"
    assert c2("loop")[-1] < 2 and c2("simonly")[0] > Decimal("7.9"), (c2("loop"), c2("simonly"))
    assert all(Decimal(r[4]) < 2 for r in (FR["astra"], L_S, FR["opus"], L_G)) and all(Decimal(r[4]) > Decimal("7.9") for r in (S_A, S_S, FR["opus_sim"], S_G)), "Tab. 4 Calls of the frontier rows"
    # supp. tab:s-main-full (hand-written rows) carries the same eight values in its last column, Unseen 300
    MF = open(os.path.join(ROOT, "tables/main_full.tex")).read().split("\n")
    for k, head in (("astra", "Codex + GPT-6 astra & measurement"), ("sol", "Codex + GPT-6.1 sol & measurement"), ("opus", "Claude Code + Opus 5.5 & measurement"), ("gemini", "Antigravity + Gemini 4 Argon & measurement")):
        i = [j for j, l in enumerate(MF) if l.strip().startswith(head)]
        assert len(i) == 1, ("tables/main_full.tex", k, len(i))
        i2 = next(m for m in range(i[0] + 1, len(MF)) if not MF[m].strip().startswith("%"))  # the simulation-only row follows, after source comments
        assert MF[i[0]].rstrip().endswith("& -- & %s \\\\" % U105[k]["loop"]["printed"]) and MF[i2].strip().startswith("\\quad simulation only") and MF[i2].rstrip().endswith("& -- & %s \\\\" % U105[k]["simonly"]["printed"]), ("tables/main_full.tex", k)
    body += [r"    \midrule"] + block("Frontier LLMs", [
        ("GPT-6 Astra", cells(S_A, "31.6", FV["astra"][0]), False),
        (ours, cells(FR["astra"], "86.8", FV["astra"][1], Gb("55.2"), FV["astra"][2], *loop_gain("astra", FR["astra"], S_A), gu=UG["astra"]), True),
        ("GPT-6.1 Sol", cells(S_S, "39.5", FV["sol"][0]), False),
        (ours, cells(L_S, "88.2", FV["sol"][1], Gb("48.7"), FV["sol"][2], *loop_gain("sol", L_S, S_S), gu=UG["sol"]), True),
        (r"Opus~5.5", cells(FR["opus_sim"], "56.6", OV["sim"]), False),
        (ours, cells(FR["opus"], "97.4", OV["ours"], Gb("40.8"), Gy(OV["gain"]), opus_gain(1), opus_gain(2), gu=UG["opus"]), True),
        (r"Gemini~4 Argon", cells(S_G, "56.6", FV["gemini"][0]), False),
        (ours, cells(L_G, "96.1", FV["gemini"][1], Gb("39.5"), FV["gemini"][2], *loop_gain("gemini", L_G, S_G), gu=UG["gemini"]), True)])
    # Hard, VLM filter: 61.0 = 139 / 228 (seeds 42 / 48 / 49), EXP-092, same candidates as R2, CK/EXP-004/e45t0-vlmB_s{0,1,2}/scores.jsonl, D-498
    VLM_HARD = "61.0"
    # W181 (D-630, D-631, D-631 add. 1: chose A, printed grey, withdrawn if the authors answers no; 11-09): sim. filter, EXP-107. Unseen = rft31_sim_hard, 235 / 296 (4 clips missing, S_drop), gain paired on the 296 common tasks; Hard = simB on the R2 candidates, 152 / 228, gain = printed row - 61.0 (D-333). Both intervals span 0.
    E107 = lambda f: json.load(open(os.path.join(REPO, "readouts/readouts/e107", f)))
    E107U, E107H = E107("unseen_out.json"), E107("hard_out.json")
    assert (E107U["row_printed"], E107U["gain_printed"], E107U["colour"], E107U["row_n"]) == ("79.4", "1.0", "grey", 296), E107U["row_printed"]
    assert (E107H["row_printed"], E107H["vlm_printed"], E107H["gain_printed"], E107H["colour"]) == ("66.7", VLM_HARD, "5.7", "grey"), E107H["row_printed"]
    assert T["sim"]["unseen_m014"] is None, "sim Unseen now has a source in tab4_e_TAprime.json"
    T["sim"]["unseen_m014"] = E107U["row_unrounded"]
    train = block(r"Trained\\policy", [  # D-665 tab4: supp. tab:s-train-rows (tables/gen/main_train.tex), no longer in Tab. 4
        ("Qwen3.5-27B, SFT", tr("start", D["r2"]["hard"]["ref_value"]), False),
        (r"\quad + VLM filter~\cite{newton}", tr("vlm", VLM_HARD), False),
        (r"\quad + Ours, sim.\ filter", tr("sim", E107H["row_printed"], Gb("%.1f" % T["sim"]["delta_e"]["diff_vs_vlm"]), Gb("%.1f" % T["sim"]["delta_m014"]["diff_vs_vlm"]), Gy(E107U["gain_printed"]), Gy(E107H["gain_printed"])), True),
        (r"\quad + Ours, meas.\ filter", tr("r2", D["r2"]["hard"]["row"], Gb("%.1f" % T["r2"]["delta_e"]["diff_vs_vlm"]), Gb("%.1f" % T["r2"]["delta_m014"]["diff_vs_vlm"]), gd("r2", "unseen"), Gb("%.1f" % (float(D["r2"]["hard"]["row"]) - float(VLM_HARD)))), True)])
    # D-661 add. 1: the whole Unmeas. column against research's re-judging (one definition for all 23 rows)
    KEYS = ["t2v__test300", "t2v_vlm__test300", "t2v_wmr__test300", "t2v_veriphy__test300", "ctl__test300", "vococo__subset100", "physagent__subset100", "newton__subset100", "q397_ours__subset100",
            "q397_sim__test300", "q397_ours__test300", "astra_sim__test300", "astra_ours__test300", "sol_sim__test300", "sol_ours__test300", "opus_sim__test300", "opus_ours__test300",
            "gemini_sim__test300", "gemini_ours__test300", "q27_sft__test300", "q27_vlm__test300", "q27_sim__test300", "q27_r2__test300"]
    assert len(PRINTED_UNMEAS) == len(KEYS) == 23, len(PRINTED_UNMEAS)
    for (name, u), k in zip(PRINTED_UNMEAS, KEYS):
        assert u == REP[k]["unmeas_x"], ("Tab. 4 Unmeas.", name, u, k, REP[k]["unmeas_x"])
    assert MR["sim"][3] == "20.0", "tables/gen/main_rows.tex: rerun tools/make_main_table.py (simulation-only Unmeas. 20.0, D-661 add. 1)"
    MFT = open(os.path.join(ROOT, "tables/main_full.tex")).read()
    assert "\\StrictCell{geminisim} & %s & 8.00 &" % S_G[3] in MFT, "tables/main_full.tex: Gemini simulation-only Unmeas."
    CAP = [l for l in open(os.path.join(ROOT, "tables/main_results.tex")).read().split("\n") if l.lstrip().startswith("\\caption{")]
    assert len(CAP) == 1 and any(re.search(r"\\NA(?![A-Za-z])", l) for l in body) == ("--: not applicable (no simulation program that we can check) or not reported" in CAP[0].split("}%")[0]), "Tab. 3: the caption's one key for -- and the cells that print -- disagree"
    assert not any(r"\NAp" in l for l in body + train), "Tab. 3 / supp. tab:s-train-rows: a row prints \\NAp (N/A); from W225 every missing cell prints \\NA"  # W225
    assert not any(re.search(r"\\NA(?![A-Za-z])", l) for l in train), "supp. tab:s-train-rows: a cell prints -- but its caption has no key for it"
    # tab:headline (tables/headline.tex, D-665 add. 4): its five rows are the Indep. and Calls cells of the rows written above
    HL = open(os.path.join(ROOT, "tables/headline.tex")).read()
    rws = [[c.strip() for c in l.rstrip().rstrip("\\").split(" & ")] for l in body if " & " in l]
    ci, cc = 2 + COLS_PRINTED.index("Indep."), 2 + COLS_PRINTED.index("Calls")
    # W204 (D-585 add. 53): the '+ pick' column of tab:headline = the simulation-only agent's best of its eight renders,
    # scored by our measurer (independent measurer, 240 single-event tasks). Source for the four frontier planners: EXP-110's
    # registered read. Its 'generator calls' lines are a known bug (all four carry Opus's value, D-670 add. 9) and are
    # read nowhere here; Tab. 4's Calls column keeps the values asserted above.
    # W212 (D-670 add. 21, D-585 add. 59): the 397B cell is the October read of the same arm (R3 item 2, D-202), which
    # until W212 printed a dash. mind_240 = independent measurer, 240 single-event tasks; sim_only.measure = our measurer's
    # pick among the agent's eight renders. The same block carries the row's Sim. and ours cells, and the pick is the
    # Indep. cell of the '+ measurement selection' row of supp. tab:s-main-full (tables/gen/strict_rows.tex); all are asserted.
    R110 = open(os.path.join(REPO, "readouts/readouts/e110/out/read110.txt")).read()
    hu = lambda x: str(Decimal(x).quantize(Decimal("0.1"), ROUND_HALF_UP))
    R3B = json.load(open(os.path.join(REPO, "exp/results/EXP-024/r3/r3b_reselect_m014_offline.json")))["mind_240"]
    assert R3B["n_tasks"] == 240 and R3B["n_tasks_expected"] == 240, ("r3b mind_240: not 240 tasks", R3B["n_tasks"])
    pct = lambda x: hu(Decimal(str(x)) * 100)
    R3PICK, R3SIM, R3OURS = pct(R3B["sim_only"]["measure"]["mean"]), pct(R3B["sim_only"]["delivered_397B"]["mean"]), pct(R3B["A_locked"]["mean"])
    msel = re.findall(r"\\gdef\\MainRowSimOnlyMeasSelIndS\{%\n(.*?)\n\}", open(os.path.join(ROOT, "tables/gen/strict_rows.tex")).read(), re.S)
    assert len(msel) == 1 and [c.strip() for c in msel[0].rstrip().rstrip("\\").split(" & ")][12] == R3PICK, ("supp. tab:s-main-full, '+ measurement selection' row: its Indep. cell is not the pick of the October readout", R3PICK, msel)
    MPICK, R110R = {"Qwen3.5-397B": R3PICK}, {}
    for key, name in (("astra", "GPT-6 Astra"), ("sol", "GPT-6.1 Sol"), ("opus", "Opus~5.5"), ("gemini", "Gemini~4 Argon")):
        blk = R110.split("\n== " + key + "\n")
        assert len(blk) == 2, ("read110.txt: block of %s" % key, len(blk))
        r, sm = re.search(r"independent measurer, 240 tasks: R ([\d.]+)\s+S\+m ([\d.]+)", blk[1]).groups()
        MPICK[name], R110R[name] = hu(sm), hu(r)
    for name in ("Qwen3.5-397B", "GPT-6 Astra", "GPT-6.1 Sol", "Opus~5.5", "Gemini~4 Argon"):
        i = [k for k, r in enumerate(rws) if r[1] == name]
        assert len(i) == 1 and rws[i[0] + 1][1] == r"\quad + Ours", ("tab:headline", name, i)
        s, o = rws[i[0]], rws[i[0] + 1]
        sv = re.fullmatch(r"([\d.]+)\\G\{\}", s[ci]).group(1)
        ov, gn = re.fullmatch(r"([\d.]+)\\G\{([\d.]+)\}", o[ci]).groups()  # \G, not \Gg: the gain's interval excludes zero
        assert "    %s & %s & %s & %s & +%s & %s & %s \\\\" % (name, sv, MPICK[name], ov, gn, s[cc], o[cc]) in HL, "tables/headline.tex: the row of %s differs from the Indep. and Calls cells of Tab. 3, or from the + pick column of read110.txt" % name
        assert name == "Qwen3.5-397B" or ov == R110R[name], ("tab:headline: the Indep. cell of %s is %s, the registered EXP-110 read has R %s" % (name, ov, R110R[name]))
        assert name != "Qwen3.5-397B" or (sv, ov) == (R3SIM, R3OURS), ("tab:headline: the 397B row's Sim. and ours cells are %s and %s, the October readout has %s and %s" % (sv, ov, R3SIM, R3OURS))
    for out, tex in ((OUT, ["% generated by paper/tools/make_main_compact.py -- do not edit (layout W104 B + Verified, W113)", r"\gdef\MainCompactBody{%"] + body + ["}"]),
                     (OUT_TRAIN, ["% generated by paper/tools/make_main_compact.py -- do not edit (the Trained-policy rows of Tab. 4, moved to supp. tab:s-train-rows, D-665 tab4)", r"\gdef\MainTrainBody{%"] + train + ["}"])):
        with open(out + ".tmp", "w") as f:
            f.write("\n".join(tex) + "\n")
        os.replace(out + ".tmp", out)
    print("\n".join(body + ["    % supp. tab:s-train-rows (tables/gen/main_train.tex)"] + train))


if __name__ == "__main__":
    main()
