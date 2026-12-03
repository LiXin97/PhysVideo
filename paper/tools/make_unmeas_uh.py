#!/usr/bin/env python3
"""Supp. tab:s-unmeas-uh: why the external agents' videos are unmeasurable on the 300 Unseen and 76 hard tasks.
Sources (W188): readouts/readouts/post109/readvc_post109b.json (EXP-109 VideoCoCo with the EXP-109b reruns merged; D-650, D-656 add. 30, 37) and
readpa_post109c.json (EXP-109 PhysAgent with the EXP-109c reruns merged; D-655, D-656 add. 36, 37), written by the authors in the shape of e109/readvc.json and readpa.json,
main readings, m0.1.4 + g0.1. Rows and their order follow tables/s_unmeas.tex (categories of readouts/unmeas_reasons); 'no clip' counts as unmeasurable, as in Tab. 4.
Also asserts the supplement's sentences on PhysAgent's Unseen / Hard runs against readpa_post109c.json (crashes before the reruns: e109/readpa.json).
Writes tables/s_unmeas_uh.tex -- do not edit that file by hand. (W184; PhysAgent columns, W185; post-109 sources, W188)"""
import json, os
from decimal import Decimal, ROUND_HALF_UP

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REPO = os.path.join(ROOT, "..")
OUT = os.path.join(ROOT, "tables/s_unmeas_uh.tex")
ROWS = [("No video produced", ("no_clip:",)), ("Delivered after its own mask check rejected the scene", ("mask_rejected",)),
        ("Requested objects not found", ("object_not_found",)), ("Camera moves", ("camera_moves",)),
        ("Object lost while tracking", ("object_lost",)), ("Requested event does not occur", ("event_absent",)),
        ("Event cut off or too short to read", ("event_too_short",)), ("Motion does not follow the event's law", ("motion_law_misfit",))]
hu = lambda x, q="0.1": str(Decimal(x).quantize(Decimal(q), ROUND_HALF_UP))  # x: Decimal


def column(d, n, total):
    cat = dict(d["unmeas_cat"])
    out = []
    for _, keys in ROWS:
        ks = [k for k in cat if any(k == p or (p.endswith(":") and k.startswith(p)) for p in keys)]
        out.append(sum(cat.pop(k) for k in ks))
    assert not cat, ("unmapped categories", cat)
    assert d["n"] == n and sum(out) == d["unmeas_n"] == total, (n, sum(out), d["unmeas_n"])
    assert abs(100 * d["unmeas_n"] / d["n"] - d["unmeas"]) < 1e-9
    return out, hu(100 * Decimal(d["unmeas_n"]) / Decimal(d["n"]))


def main():
    vc = json.load(open(os.path.join(REPO, "readouts/readouts/post109/readvc_post109b.json")))
    u, pu = column(vc["unseen300"], 300, 229)
    h, ph = column(vc["hard76"], 76, 51)
    assert (pu, ph) == ("76.3", "67.1") and u == [1, 0, 19, 2, 36, 82, 22, 67] and h == [0, 0, 12, 1, 11, 12, 4, 11], (pu, ph, u, h)
    # W185 (D-655, 11-10): PhysAgent, same reading
    pa = json.load(open(os.path.join(REPO, "readouts/readouts/post109/readpa_post109c.json")))
    au, apu = column(pa["unseen300"], 300, 282)
    ah, aph = column(pa["hard76"], 76, 74)
    assert (apu, aph) == ("94.0", "97.4"), (apu, aph)
    assert au == [18, 31, 5, 0, 14, 110, 25, 79] and ah == [0, 4, 0, 0, 3, 24, 8, 35], (au, ah)
    # the supplement's sentences on these runs (supp.tex, paragraph on PhysAgent and the paragraph on unmeasurable videos)
    U, H = pa["unseen300"], pa["hard76"]
    UF, HF = pa["unseen300/no-t2v-k0-fallback"], pa["hard76/no-t2v-k0-fallback"]  # the same reading without the tasks whose input image fell back to a T2V frame
    fb = (U["n"] - UF["n"], H["n"] - HF["n"])
    assert fb == (61, 1) and (U["pass_n"], H["pass_n"], UF["pass_n"], HF["pass_n"]) == (0, 0, 0, 0), fb
    st = lambda d, k: d["status"].get(k, 0)  # W188: hard76 has no crash_noclip key after the reruns
    assert (st(U, "crash_noclip"), st(H, "crash_noclip"), st(U, "mask_reject_clip"), st(H, "mask_reject_clip")) == (au[0], ah[0], au[1], ah[1]) == (18, 0, 31, 4)
    calls = (hu(Decimal(repr(U["calls_mean"])), "0.01"), hu(Decimal(repr(H["calls_mean"])), "0.01"))
    assert calls == ("7.52", "8.00") and (U["calls_mean_with_clip"], H["calls_mean_with_clip"]) == (8.0, 8.0), calls
    # videos that exist and passed its mask check: unmeasurable, measured but outside the tolerance, gate fail; nothing else, and no pass
    rest = [d["n"] - st(d, "crash_noclip") - st(d, "mask_reject_clip") for d in (U, H)]
    assert rest == [251, 72] and [st(d, "unmeasurable") + st(d, "measure_fail") + st(d, "gate_fail") for d in (U, H)] == rest and st(H, "gate_fail") == 0 and st(U, "pass") == st(H, "pass") == 0, rest
    assert st(U, "unmeasurable") + au[0] + au[1] == sum(au) and st(H, "unmeasurable") + ah[0] + ah[1] == sum(ah)
    # stage of the crashes left after the EXP-109c reruns (by the EXP-109 rule: the counted attempt's agent.log, last script started before the crash; D-656 add. 37):
    # rebuilding the scene 2, running its simulation 16, planning loop 0 (18 Unseen, 0 hard); none out of memory (109c voids those as our machine's fault); not in readpa_post109c.json.
    # P1-test3-0000: its three 109c attempts were voided (out of memory on our machine), so its EXP-109 run counts (a crash in its simulation). Before the reruns (EXP-109): 9, 77, 1 of 87
    CR = (2, 16, 0)
    assert sum(CR) == au[0] + ah[0] == 18, CR
    # crashes before the reruns (EXP-109) and Unseen tasks whose input image the reruns changed (EXP-109c segment B): both printed in the supplement
    PA0 = json.load(open(os.path.join(REPO, "readouts/readouts/e109/readpa.json")))
    C0 = (PA0["unseen300"]["status"]["crash_noclip"], PA0["hard76"]["status"]["crash_noclip"])
    SWU = len(json.load(open(os.path.join(REPO, "readouts/readouts/e109c/read109c_unseen300.json")))["swapped_tasks"])
    assert C0 == (82, 5) and SWU == 4, (C0, SWU)
    S = open(os.path.join(ROOT, "supp.tex")).read()
    for sent in ("On %d tasks (%d Unseen, %d hard) this frame was not available" % (sum(fb), fb[0], fb[1]),
                 "Its pipeline crashed on %d Unseen and %d hard tasks in the first run." % C0,
                 "After the reruns, which changed the image of %d Unseen tasks as on the subset, it still crashes on %d Unseen tasks and on %s hard task." % (SWU, au[0], "no" if ah[0] == 0 else "%d" % ah[0]),
                 "Of these, %d crashed while it ran the simulation that it had set up and %d while it rebuilt the scene from the input image." % (CR[1], CR[0]),
                 "Its mask check rejected the scene on %d and %d further tasks" % (au[1], ah[1]),
                 "Of the other %d Unseen and %d hard videos, our measurer cannot read %d and %d" % (rest[0], rest[1], st(U, "unmeasurable"), st(H, "unmeasurable")),
                 "%d and %d are measured but outside the tolerance, and %d Unseen videos fail the gate" % (st(U, "measure_fail"), st(H, "measure_fail"), st(U, "gate_fail")),
                 "%s\\%% and %s\\%% of these tasks are unmeasurable" % (apu, aph),
                 "it uses %s and %s generator calls per task on average" % calls,
                 "On these tasks, %s\\%% and %s\\%% are unmeasurable for VideoCoCo, and %s\\%% and %s\\%% for PhysAgent." % (pu, ph, apu, aph)):
        assert S.count(sent) == 1, ("supp.tex sentence missing or repeated", sent)
    L = ["% Generated by tools/make_unmeas_uh.py from readouts/readouts/post109/readvc_post109b.json and readpa_post109c.json (D-650, D-655, D-656 add. 37); do not edit by hand.",
         r"\begin{table*}[t]",  # caption above the table (author kit; layout of 2026-11-10)
         r"  \caption{\textbf{Why the external agents' videos are unmeasurable on Unseen and Hard} (tasks, of 300 and 76), read as \cref{tab:s-unmeas}.}",
         r"  \label{tab:s-unmeas-uh}", r"  \centering", r"  \footnotesize", r"  \setlength{\tabcolsep}{5pt}", r"  \begin{tabular}{@{}l r r r r@{}}", r"    \toprule",
         r"    & \multicolumn{2}{c}{VideoCoCo} & \multicolumn{2}{c@{}}{PhysAgent} \\", r"    \cmidrule(lr){2-3}\cmidrule(l){4-5}",
         r"    & Unseen & Hard & Unseen & Hard \\", r"    \midrule"]
    L += [r"    %s & %d & %d & %d & %d \\" % (name, a, b, c, d) for (name, _), a, b, c, d in zip(ROWS, u, h, au, ah)]
    L += [r"    \midrule", r"    Total unmeasurable & %d & %d & %d & %d \\" % (sum(u), sum(h), sum(au), sum(ah)),
          r"    Share of the tasks (\%%) & %s & %s & %s & %s \\" % (pu, ph, apu, aph), r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"]  # table*: the mask-check row is too long for one column (W185)
    with open(OUT + ".tmp", "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(OUT + ".tmp", OUT)
    print("\n".join(L))


if __name__ == "__main__":
    main()
