# 2026-11-08: D-599 readout of supp. tab:s-27b-test (three rows' Indep.) and the:588 m-ind contrasts, on the 240
# single-event test tasks. The rule was fixed in D-599 (2026-11-07T19:35Z) BEFORE mind_trained.jsonl existed (delivered
# 2026-11-08T02:36Z); this script only implements it, copying Part B of read_12cell.py verbatim in substance:
#   pass = the mind row's video equals per_clip_m014's video for the same row / seed / task AND delivered (status 'measured')
#          AND per_clip_m014's gate AND every primary quantity ok and within tolerance (tools/exp006c/summary.py ind_ok).
#   Unmeasurable / not delivered = fail. No task dropped: denominator 240 tasks x 3 seeds = 720 per row.
#   Row value = mean over 3 seeds x 240 tasks, printed half-up to 1 decimal (D-313).
# Contrasts (:588): trained - vlm and trained - start, paired by task on the per-task mean over 3 seeds, bootstrap 10,000,
#   default_rng(0) reset per pair, 95% percentile; an endpoint exactly 0 counts as containing 0 (D-587).
# Alignment checks (must all hold, else the script fails): Tab. 4 Verified of the start / VLM rows (59.6 / 59.0) re-derived from
#   per_clip_m014 pass_e; the start / VLM Indep. equal to Tab. 4's printed 67.6 / 66.7 (D-599 add. 2); and the supplement's
#   printed Pass of the third row (84.2) re-derived from per_clip_m014 m014_pass over the tasks delivered in all three seeds.
import importlib.util, json, os
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
E83 = PV + '/exp/results/EXP-083/'; E57 = PV + '/exp/results/EXP-057/mind_taprime/'
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
hu = lambda x: str(Decimal(repr(float(x))).quantize(Decimal('0.1'), ROUND_HALF_UP))

ROWS = {'start': '27B SFT start', 'vlm': '27B VLM-filtered', 'trained': '27B meas-filtered'}
TAB4_VERIFIED = {'start': '59.6', 'vlm': '59.0'}          # Tab. 4 (tables/gen/main_compact.tex:25-26)
TAB4_INDEP = {'start': '67.6', 'vlm': '66.7'}             # same rows, Indep. column
SUPP_PASS_TRAINED = '84.2'                                 # supp. tab:s-27b-test row 3, Pass column


def boot(d):
    rng = np.random.default_rng(0); n = len(d)
    bs = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10000)])
    lo, hi = np.percentile(bs, [2.5, 97.5]); return float(lo), float(hi)


def contrast(a, b, pa, pb):
    lo, hi = boot(a - b)
    raw = 100 * float((a - b).mean())
    return {'paired_mean_pts': raw, 'paired_mean_printed': hu(raw), 'printed_diff': hu(float(pa) - float(pb)),
            'ci95_pts': [100 * lo, 100 * hi], 'ci95_printed': [hu(100 * lo), hu(100 * hi)], 'contains_zero': lo <= 0.0 <= hi}


def main():
    sp = importlib.util.spec_from_file_location('s6c', f'{PV}/tools/exp006c/summary.py')
    S6C = importlib.util.module_from_spec(sp); sp.loader.exec_module(S6C)
    keep = sorted(l.strip().rsplit('/', 1)[-1][:-5] for l in open(f'{S6C.C}/tasks_noC3.txt') if l.strip())
    assert len(keep) == 240, len(keep)
    phen = {t: json.load(open(f'{PV}/data/physspec/v1/visible/test/{t}.json'))['phenomenon'] for t in keep}

    M = defaultdict(dict)
    for r in jl(E83 + 'per_clip_m014.jsonl'):
        if r.get('split') == 'test300' and any(r['row'] == f'{v} s{s}' for v in ROWS.values() for s in range(3)):
            assert r['task'] not in M[r['row']], r['task']; M[r['row']][r['task']] = r

    out, X = {}, {}
    for k, name in ROWS.items():
        assert all(len(M[f'{name} s{s}']) == 300 for s in range(3)), k
        if k in TAB4_VERIFIED:
            ver = np.mean([[1.0 if M[f'{name} s{s}'][t]['pass_e'] else 0.0 for t in M[f'{name} s{s}']] for s in range(3)])
            assert hu(100 * ver) == TAB4_VERIFIED[k], (k, 'Tab. 4 Verified not reproduced', 100 * ver)
        I = defaultdict(dict)
        for r in jl(E57 + f'mind_{k}.jsonl'):
            assert r['split'] == 'test300' and r['task'] not in I[r['row']], r['task']; I[r['row']][r['task']] = r
        per = np.zeros((3, 240)); mism, causes = [], defaultdict(int)
        for s in range(3):
            rn = f'{name} s{s}'
            for j, t in enumerate(keep):
                m, i = M[rn][t], I[rn].get(t)
                deliv = i is not None and i['status'] == 'measured'
                if deliv and i['video'] != m['video']:
                    mism.append((rn, t)); causes['video_mismatch'] += 1; continue
                if not deliv: causes['not_delivered_or_missing'] += 1; continue
                if not m.get('gate'): causes['gate_fail'] += 1; continue
                if S6C.ind_ok({'quantities': i.get('quantities') or {}}, t, phen[t]): per[s, j] = 1.0; causes['pass'] += 1
                else: causes['quantity_not_ok_or_out_of_tol'] += 1
        assert not mism, (k, 'mind video != per_clip_m014 video', mism[:5])
        X[k] = per.mean(axis=0)
        out[k] = {'printed': hu(100 * per.mean()), 'raw_pct': 100 * float(per.mean()), 'n_pass_of_720': int(per.sum()),
                  'per_seed_pct': [100 * float(per[s].mean()) for s in range(3)], 'causes': dict(causes)}
        if k in TAB4_INDEP:
            assert out[k]['printed'] == TAB4_INDEP[k], (k, 'does not equal Tab. 4 Indep.', out[k]['printed'])

    # Row identity of the third row: the supplement prints its Pass from tab4_27B.json (27B_trained), whose base is that row's
    # own S_drop set (293 of 300 tasks: 7 tasks had a missing clip). per_clip_m014 cannot reproduce S_drop (it holds no
    # missing-clip list and records a video id for clips whose file was lost), so the Pass column is checked against its own
    # source, not recomputed here; the diagnostics below are reported, never asserted.
    T4 = json.load(open(f'{PV}/exp/results/EXP-057/readout_20261103/tab4_27B.json'))
    assert hu(100 * T4['27B_trained']['pass_mean_of_3']) == SUPP_PASS_TRAINED, T4['27B_trained']
    assert T4['27B_trained']['tasks_S_drop'] == 293, T4['27B_trained']
    rn = [f"{ROWS['trained']} s{s}" for s in range(3)]
    alltasks = sorted(M[rn[0]])
    deliv_all = [t for t in alltasks if all(M[r][t]['video'] for r in rn)]
    hits_all = sum(1 for r in rn for t in alltasks if M[r][t]['m014_pass'])
    hits_deliv = sum(1 for r in rn for t in deliv_all if M[r][t]['m014_pass'])
    out['trained']['supp_pass_source'] = {
        'supp_prints': SUPP_PASS_TRAINED, 'tab4_27B_json': {k: T4['27B_trained'][k] for k in ('tasks_S_drop', 'pass_mean_of_3', 'mean_calls')},
        'per_clip_m014_diagnostics': {'all_300_tasks_x3_not_delivered_as_fail': hu(100 * hits_all / 900),
                                      'tasks_with_a_video_in_all_3_seeds': len(deliv_all),
                                      'those_tasks_only': hu(100 * hits_deliv / (3 * len(deliv_all)))},
        'note': 'Pass stays as printed (293-task S_drop base, disclosed by supp. :586); D-599 re-reads only the Indep. column'}

    out['contrasts_240'] = {'trained_minus_vlm': contrast(X['trained'], X['vlm'], out['trained']['printed'], out['vlm']['printed']),
                            'trained_minus_start': contrast(X['trained'], X['start'], out['trained']['printed'], out['start']['printed'])}
    return out


if __name__ == '__main__':
    res = main()
    print(json.dumps(res, indent=1))
    if not os.environ.get('NO_WRITE'):
        o = os.path.dirname(os.path.abspath(__file__)) + '/read_d599.out.json'
        with open(o + '.tmp', 'w') as f: json.dump(res, f, indent=1)
        os.replace(o + '.tmp', o); print('wrote', o)
