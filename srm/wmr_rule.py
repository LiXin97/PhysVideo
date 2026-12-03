"""WMReward selection direction (EXP-002 spec: 'select the SMALLEST surprise'; wmreward.py: wmr_score = mean(1 - cos), lower = more plausible).
Until 2026-11-03 every selector took the LARGEST wmr_score (t2v_select.py, a1_pool_readout.py, exp007b/c/d readout.py, exp056 readout56.py), the
opposite of the registered rule (found in a code review on 11-03, EXP-080 stage 0b; impact: exp/results/WMR-FIX/).
Rule now (default): the candidate with the smallest wmr_score wins, ties -> lower k, a clip without a score is worst.
Env WMR_RULE=max_legacy reproduces the old selection (only to reproduce results computed before the fix; never for a new readout).
key(score, k)    -> max()-style key (bigger = better); use: max(S, key=lambda c: key(c["wmr"], c["k"]))
rank_key(score)  -> min()-style key (smaller = better, None = inf); readout56's strict_rank input."""
import math
import os

RULE = os.environ.get("WMR_RULE", "min")
assert RULE in ("min", "max_legacy"), RULE


def key(score, k):
    if score is None:
        return (-math.inf, -k)
    return (-score, -k) if RULE == "min" else (score, -k)


def rank_key(score):
    if score is None:
        return math.inf
    return score if RULE == "min" else -score
