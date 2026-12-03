# independent recompute of EXP-080 v2 main reading (spec section 4-5), written without reading e80_readout.py logic beyond directions.
import json, math, sys, numpy as np
P = (__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + '/exp/results/EXP-080/v2/formal/')
pairs = [json.loads(l) for l in open(P + 'pairs.jsonl')]
DIR = {"m014": "min", "mind": "min", "malt": "min", "vlm": "max", "wmr": "min"}
def val(x):
    if x is None: return None
    if x == 'inf': return math.inf
    x = float(x); return None if math.isnan(x) else x
def score(a, b, d):
    if a is None or b is None: return 0.5
    if a == b: return 0.5
    return 1.0 if ((a < b) if d == 'min' else (a > b)) else 0.0
fams = ['P2', 'P3', 'P5']
thr = {}
for f in fams:
    A = [p['F_peak_A'] for p in pairs if p['family'] == f and p['F_peak_A'] is not None and math.isfinite(p['F_peak_A']) and p['F_peak_A'] > 0]
    thr[f] = 0.1 * float(np.median(A))
def close(p):
    a, b = p['F_peak_A'], p['F_peak_B']
    for x in (a, b):
        if x is None or not math.isfinite(x) or x <= 0 or x < thr[p['family']]: return False
    return max(a, b) / min(a, b) <= 1.15
def reading(v, only_close, fam_list):
    per = {}
    for f in fam_list:
        t = {}
        for p in pairs:
            if p['family'] != f or (only_close and not close(p)): continue
            s = p['scores'][v]; t.setdefault(p['task_id'], []).append(score(val(s['A']), val(s['B']), DIR[v]))
        per[f] = {k: float(np.mean(x)) for k, x in t.items()}
    return per
def boot(per, fam_list, draws=10000, seed=0):
    rng = np.random.default_rng(seed)
    arrs = {f: np.array(list(per[f].values())) for f in fam_list}
    out = []
    for _ in range(draws):
        tot = 0.0; n = 0
        for f in fam_list:
            a = arrs[f]; idx = rng.integers(0, len(a), len(a)); tot += a[idx].sum(); n += len(a)
        out.append(tot / n)
    return np.percentile(out, [2.5, 97.5])
res = {}
for f in fams:
    cp = [p for p in pairs if p['family'] == f and close(p)]
    print(f, 'thr', round(thr[f], 5), 'close pairs', len(cp), 'close tasks', len({p['task_id'] for p in cp}))
for v in DIR:
    for oc in (True, False):
        per = reading(v, oc, fams)
        allv = [x for f in fams for x in per[f].values()]
        pt = float(np.mean(allv)); ci = boot(per, fams)
        fam_pts = {f: round(float(np.mean(list(per[f].values()))), 4) for f in fams}
        print(v, 'close' if oc else 'all', 'combined', round(pt, 4), [round(c, 4) for c in ci], fam_pts)
        res[f"{v}_{'close' if oc else 'all'}"] = {"combined": pt, "ci95": list(ci), "families": fam_pts}
json.dump(res, open('chk80_out.json', 'w'), indent=1)
