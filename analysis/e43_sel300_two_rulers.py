"""EXP-043 sel300 ground-truth re-render: which of m0.1.4 and m-alt-v1 is more accurate on the C3 clips where simulation = ground truth (follow-up to D-185 add. 14).
Weighted to the 1,600 tasks by the sampling design (stratified by the r1 label: 150 drawn from each of rejected 506 / accepted 1,093); stratified bootstrap, 10,000 draws, seed 0.
Sensitivity: re-stratified by the re-render label. Descriptive only; no registered readout is changed."""
import json, collections, numpy as np
ROWS = (__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + '/exp/results/EXP-043/malt_sel300_rows.jsonl')
OUT = (__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + '/analysis/e43_sel300_two_rulers_20261020.json')
N_POP = {'rejected': 506, 'accepted': 1093}
Q = ['approach_speed_mps', 'struck_speed_ratio']
R = [json.loads(l) for l in open(ROWS)]

def get(r, ruler, q):
    m = r[ruler][q]
    ok = m['status'] == 'ok' and m['rel_signed'] is not None
    return ok, (m['rel_signed'] if ok else np.nan)

def stats(rows, w):
    out = {}
    for ruler in ['m014_rerender', 'malt']:
        for q in Q:
            ok = np.array([get(r, ruler, q)[0] for r in rows]); e = np.array([get(r, ruler, q)[1] for r in rows])
            ww = w / w.sum()
            meas = (ww * ok).sum()
            within = (ww * (ok & (np.abs(np.nan_to_num(e, nan=9)) <= 0.05))).sum()
            em = e[ok]; wm = w[ok]
            mean_signed = (wm * em).sum() / wm.sum() if ok.any() else np.nan
            mean_abs = (wm * np.abs(em)).sum() / wm.sum() if ok.any() else np.nan
            for k, v in dict(measurable=meas, within5_unmeas_fail=within,
                             within5_given_meas=within / meas if meas else np.nan,
                             mean_signed=mean_signed, mean_abs=mean_abs).items():
                out[f'{ruler}.{q}.{k}'] = v
        okj = np.array([all(get(r, ruler, q)[0] and abs(get(r, ruler, q)[1]) <= 0.05 for q in Q) for r in rows])
        out[f'{ruler}.both_within5'] = (w * okj).sum() / w.sum()
    # paired: difference of |error| where both rulers measure (m0.1.4 − m-alt); > 0 means m-alt is more accurate
    for q in Q:
        both = np.array([get(r, 'm014_rerender', q)[0] and get(r, 'malt', q)[0] for r in rows])
        d = np.array([abs(get(r, 'm014_rerender', q)[1]) - abs(get(r, 'malt', q)[1]) if b else 0 for r, b in zip(rows, both)])
        out[f'paired_absdiff.{q}'] = (w[both] * d[both]).sum() / w[both].sum() if both.any() else np.nan
        out[f'paired_n.{q}'] = int(both.sum())
    return out

def weights(rows, key):
    n = collections.Counter(r[key] for r in rows)
    return np.array([N_POP[r[key]] / n[r[key]] for r in rows])

def run(key):
    rows = R; w = weights(rows, key)
    point = stats(rows, w)
    rng = np.random.default_rng(0)
    idx = {s: [i for i, r in enumerate(rows) if r[key] == s] for s in N_POP}
    boots = collections.defaultdict(list)
    for _ in range(10000):
        b = [rows[i] for s in N_POP for i in rng.choice(idx[s], len(idx[s]), replace=True)]
        for k, v in stats(b, weights(b, key)).items():
            boots[k].append(v)
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boots.items() if not k.startswith('paired_n')}
    return {k: {'point': float(v), 'ci95': ci.get(k)} for k, v in point.items()}

res = {'rows': ROWS, 'rows_commit': '<RUN_COMMIT>', 'n': len(R), 'pop': N_POP, 'boot': '分层 bootstrap 10,000，种子 0',
       'by_stratum_raw': {}, 'main_r1_strata': run('r1_label'), 'sens_rerender_strata': run('rerender_label')}
for s in N_POP:
    rows = [r for r in R if r['r1_label'] == s]
    d = {}
    for ruler in ['m014_rerender', 'malt']:
        for q in Q:
            v = [get(r, ruler, q) for r in rows]
            e = [x for ok, x in v if ok]
            d[f'{ruler}.{q}'] = dict(n_meas=len(e), median_signed=float(np.median(e)) if e else None,
                                      within5=sum(abs(x) <= 0.05 for x in e))
    d['malt_unmeas_status'] = dict(collections.Counter(r['malt']['approach_speed_mps']['status'] for r in rows if r['malt']['approach_speed_mps']['status'] != 'ok'))
    res['by_stratum_raw'][s] = d
json.dump(res, open(OUT + '.tmp', 'w'), ensure_ascii=False, indent=1)
import os; os.replace(OUT + '.tmp', OUT)
print(json.dumps(res['by_stratum_raw'], ensure_ascii=False, indent=0)[:2500])
for k, v in res['main_r1_strata'].items(): print('MAIN', k, round(v['point'], 4), [round(x, 4) for x in v['ci95']] if v['ci95'] else '')
for k, v in res['sens_rerender_strata'].items():
    if 'within5' in k or 'paired_absdiff' in k: print('SENS', k, round(v['point'], 4))
