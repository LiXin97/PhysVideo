# tab4_floor_ceiling (2026-11-10): row files for tab:s-main-full rows that are not in Tab. 4 (new keys; existing keys untouched).
#   q397_vlmvideo  Video-VLM (locked, b8)            CK/EXP-032/e32-test-restricted_vlm_video-b8/scores.jsonl   (make_main_table.py locked_rows)
#   q397_ctledits  Reconciliation w/ control edits   CK/EXP-002/test-measure_seq/scores.jsonl                   (agent_rows, arm measure_seq)
#   q397_meassel   sim-only + measurement selection  exp/results/EXP-024/r3/r3b_reselect_m014_offline.json picks + CK/EXP-024/r3/r3_{meas_m014,gate}.jsonl
#   t2v_oracle / ctl_oracle  best of 8 by measurement (= oracle), exact selection weights (measure_probs copied from make_main_table.py)
#                    over the 16-clip pools of exp/results/EXP-002/test/a1_{t2v,ctl}_clips.jsonl; per-quantity values from rows/{t2v,ctl}__test300.jsonl
import json, os, sys
from math import comb, inf
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
HERE = PV + '/readouts/tab4_floor_ceiling'
sys.path.insert(0, PV + '')
from srm.consts import PRIMARY
jl = lambda p: [json.loads(l) for l in open(p) if l.strip()]
_h = {}
hid = lambda t: _h.setdefault(t, json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json")))


def write(key, recs):
    p = f'{HERE}/rows/{key}__test300.jsonl'
    with open(p + '.tmp', 'w') as f:
        f.write(''.join(json.dumps(x) + '\n' for x in recs))
    os.replace(p + '.tmp', p)
    print(key, len(recs), len({x['task_id'] for x in recs}))


def from_scores(key, path):
    sc = jl(path)
    assert len(sc) == 300 and len({r['task_id'] for r in sc}) == 300, (key, len(sc))
    recs = []
    for s in sc:
        t = s['task_id']; h = hid(t); pq = s.get('per_quantity') or {}
        per = {q: {'measured': (pq.get(q) or {}).get('measured'), 'status': (pq.get(q) or {}).get('status', 'missing'), 'ref': h['key_quantities'][q]} for q in PRIMARY[h['phenomenon']]}
        recs.append({'task_id': t, 'weight': 1.0, 'clip_id': s['episode_id'], 'delivered': bool(s['delivered']), 'gate_pass': bool(s.get('gate_pass')),
                     'per_quantity': per, 'pass_recorded': bool(s['pass']), 'verified_e': None, 'src': path})
    write(key, recs)


from_scores('q397_vlmvideo', f'{CK}/EXP-032/e32-test-restricted_vlm_video-b8/scores.jsonl')
from_scores('q397_ctledits', f'{CK}/EXP-002/test-measure_seq/scores.jsonl')
from_scores('q397_vlmvideo_ctl', f'{CK}/EXP-002/test-vlm_video/scores.jsonl')  # Video-VLM, with control edits (agent_rows, arm vlm_video)

# measurement selection: the picked clip of each task (no render -> not delivered)
off = json.load(open(f'{PV}/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json'))
M = {r['video_id']: r for r in jl(f'{CK}/EXP-024/r3/r3_meas_m014.jsonl')}
G = {r['video_id']: r for r in jl(f'{CK}/EXP-024/r3/r3_gate.jsonl')}
recs = []
for t, p in sorted(off['per_task'].items()):
    h = hid(t)
    if p['n_clips'] == 0:
        recs.append({'task_id': t, 'weight': 1.0, 'clip_id': None, 'delivered': False, 'gate_pass': None, 'per_quantity': {}, 'pass_recorded': False, 'verified_e': None, 'src': 'r3b: no render'})
        continue
    v = p['measure_pick']; k = int(v.rsplit('-v', 1)[1])
    m = (M.get(v) or {}).get('quantities') or {}
    per = {q: {'measured': (m.get(q) or {}).get('value'), 'status': (m.get(q) or {}).get('status', 'missing'), 'ref': h['key_quantities'][q]} for q in PRIMARY[h['phenomenon']]}
    meas_flag = all(x['status'] == 'ok' for x in per.values())
    assert meas_flag == bool(p['clip_measurable'][k - 1]), (t, v, meas_flag, p['clip_measurable'][k - 1])
    recs.append({'task_id': t, 'weight': 1.0, 'clip_id': v, 'delivered': True, 'gate_pass': bool((G.get(v) or {}).get('pass')), 'per_quantity': per,
                 'pass_recorded': bool(p['values']['measure']), 'verified_e': None, 'src': 'r3b_reselect_m014_offline.json + CK/EXP-024/r3/r3_{meas_m014,gate}.jsonl'})
write('q397_meassel', recs)


def measure_probs(cs, k=8):
    n = len(cs)
    order = sorted(range(n), key=lambda i: (inf if cs[i]['sel_measure'] is None else cs[i]['sel_measure'], -(cs[i].get('conf') or 0.0), cs[i]['k']))
    p = [0.0] * n
    for r, i in enumerate(order):
        p[i] = comb(n - 1 - r, k - 1) / comb(n, k)
    return p


for pool in ('t2v', 'ctl'):
    base = {x['clip_id']: x for x in jl(f'{HERE}/rows/{pool}__test300.jsonl')}
    clips = {}
    for c in jl(f'{PV}/exp/results/EXP-002/test/a1_{pool}_clips.jsonl'):
        if c['present']:
            clips.setdefault(c['task_id'], []).append(c)
    recs = []
    for t, cs in sorted(clips.items()):
        for p, c in zip(measure_probs(cs), cs):
            if p <= 0:
                continue
            b = dict(base[c['video_id']])
            assert bool(b['gate_pass']) == bool(c['gate']) and (all(v['status'] == 'ok' for v in b['per_quantity'].values()) == bool(c['measurable'])), c['video_id']
            b['weight'] = p; b['src'] = f'a1_{pool}_clips.jsonl measure pick weight + rows/{pool}__test300.jsonl per_quantity'
            recs.append(b)
    write(f'{pool}_oracle', recs)
