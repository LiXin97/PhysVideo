"""Exact selection values for the paper generators (see paper/tools/exact_data/README.md).
Everything is returned at full precision (fractions, not percent); round once when printing."""
import json, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exact_data")
S = json.load(open(os.path.join(D, "exact_summary_fullprec_ci.json")))
NOISE = json.load(open(os.path.join(D, "noise_exact_fullprec.json")))
VQ = json.load(open(os.path.join(D, "vq_exact.json")))
J38 = json.load(open(os.path.join(D, "judge38_exact.json")))  # EXP-077 (2): Qwen3.8-27B judge, merged as 'vlm38'
for _k, _v in J38["pass"].items():
    S[_k]["vlm38"] = _v
S["diff"].update(J38["diff"])
S["fail_b8"]["vlm38"] = J38["fail_b8"]
POOL = {"ctl": "ctl300_m014", "ctl_mind": "ctl240_mind", "ctl240": "ctl240_m014", "t2v": "t2v300_m014"}
SEL = {"vlm": "vlm397"}  # readout key -> exact key


def k(sel):
    return SEL.get(sel, sel)


def pass_rate(pool, sel, b=8):
    return S[f"{POOL[pool]}_b{b}"][k(sel)]


def diff(pool, a, c, b=8):
    """paired a - c: (mean, lo, hi)"""
    d = S["diff"][f"{POOL[pool]}_b{b}:{k(a)}-{k(c)}"]
    return d["mean"], d["ci95"][0], d["ci95"][1]


def fail(sel):
    return S["fail_b8"][k(sel)]


def per_phen(pool, phen, sel):
    return S[f"per_phen_{pool}_b8"][phen][k(sel)]


def gated(sel):  # EXP-022 B, 240 single-event tasks, m-ind, b8
    return S["B"]["single240_mind"]["pass_B"][k(sel)]


def gated_diff():
    d = S["B"]["single240_mind"]["measure-vlm61"]
    return d["mean"], d["ci95"][0], d["ci95"][1]
