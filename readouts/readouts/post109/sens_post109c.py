#!/usr/bin/env python3
"""Descriptive recompute (research, 2026-11-11): PhysAgent b8 under the raw and rt readings on the merged 100-task subset
(EXP-081b rows for 80 tasks, EXP-109c segment A rows for the 20 rerun tasks). Pick = rs pick. No new rule; read081b's own cell/boot."""
import json, glob, os, re, sys, collections
from decimal import Decimal, ROUND_HALF_UP
PV=os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); SC=PV+'/readouts/readouts'
sys.path.insert(0, PV+'')
from srm.consts import PRIMARY
from srm.tolerance import within
# --- exec read081b's own source (lines 1-30: loaders, boot, passf, cell), unmodified
src=open(SC+'/e081b/read081b.py').read().split('\n')
head='\n'.join(src[:30]); assert src[26].startswith('def cell(') and src[30].startswith("print('== main")
exec(head)
# OLD check
def cap(f):
    import io, contextlib
    b=io.StringIO()
    with contextlib.redirect_stdout(b): f()
    return re.sub(r'np\.float64\(([^)]*)\)',r'\1',b.getvalue()).strip().split('\n')  # numpy>=2 repr only
def old_lines():
    for rd in ('raw','rt'):
        cell(f'recon-b8/m014/{rd}',lambda t:rec[t],passf('P1-b8','m014',rd),T)
        cell(f'recon-b8/mind/{rd}',lambda t:reci[t],passf('P1-b8','mind',rd),SE)
old=cap(old_lines)
ref=[l for l in open(SC+'/e081b/read081b_out.txt').read().split('\n')]
first=lambda k:next(l for l in ref if l.startswith(k+':'))
for l in old:
    assert l==first(l.split(':')[0]), ('OLD MISMATCH',l,first(l.split(':')[0]))
print('OLD check: reproduced read081b lines exactly'); print('\n'.join(old))
OLDOUT={k:dict(v) for k,v in out.items()}
# --- NEW
D=json.load(open(SC+'/e109c/read109c_subset100.json')); RR=D['rerun_tasks']; PM=D['per_task_merged']
assert len(RR)==20 and set(RR)<=set(T)
A=D['inputs']['A']['SCORE']; assert A.endswith('EXP-109c/A_subset100/run')
tab=[json.loads(l) for l in open(D['tables']['MAIN']['path'])]
NB={r['task']:r for r in tab if r['arm']=='P1-b8'}; assert set(NB)==set(RR)
picks=json.load(open(A+'/selector/picks.json'))
for t in RR:
    k=picks[t]['k'] if t in picks else None; assert k==NB[t]['seed'], (t,k,NB[t]['seed'])
DUPS=set()
def rows(pats):
    d=collections.defaultdict(list)
    for p in pats:
        for f in sorted(glob.glob(f'{A}/{p}')):
            for l in open(f):
                if l.strip(): r=json.loads(l); d[r['video_id']].append(r)
    strip=lambda r:json.dumps({k:w for k,w in r.items() if k!='wall_s'},sort_keys=True)  # wall_s = timing of the measuring call, not content
    for v,x in d.items():
        for y in x[1:]:
            assert strip(y)==strip(x[0]), ('dup differs',v)
            DUPS.add(v)
    return {v:x[0] for v,x in d.items()}
READ=('rs','raw','rt'); MF={'rs':'mind_rs','raw':'mind_full16','rt':'mind_rt'}
M={r:rows([f'measure/m014_{r}_[0-9]*.jsonl']+(['measure_incr/m014_rs_incr.jsonl'] if r=='rs' else [])) for r in READ}
G={r:rows([f'measure/gate_{r}_[0-9]*.jsonl']) for r in READ}
I={r:rows([f'measure/{MF[r]}_[0-9]*.jsonl']) for r in READ}
def status(t,rd,ruler):
    c=NB[t]; k=c['seed']
    if k is None: row=None
    else: row=(M if ruler=='m014' else I)[rd].get(f"{t}::seed{k}::{rd if ruler=='m014' else MF[rd].split('_')[1]}")
    if row is None:
        assert c['kind']=='flow_crash', (t,rd,ruler,c['kind'])   # a clip must have a row
        return 'crash_noclip'
    h=json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json")); kq=h['key_quantities']; q=row.get('quantities') or {}
    det=[((q.get(n) or {}).get('status')=='ok', (q.get(n) or {}).get('status')=='ok' and within(n,(q.get(n) or {}).get('value'),kq[n])) for n in PRIMARY[h['phenomenon']]]
    meas,ok=all(a for a,_ in det),all(b for _,b in det)
    gate=None
    if ruler=='m014': gate=bool((G[rd].get(f'{t}::seed{k}::{rd}') or {}).get('pass'))
    st='unmeasurable' if not meas else ('gate_fail' if ruler=='m014' and not gate else ('measure_fail' if not ok else 'pass'))
    return 'mask_reject_clip' if c['mask_rejected'] else st
NEW={t:{} for t in RR}
for t in RR:
    for rd in READ:
        NEW[t][f'm014_{rd}']=status(t,rd,'m014')
        NEW[t][f'mind_{rd}']='na_c3' if t.startswith('C3') else status(t,rd,'mind')
        for ru in ('m014','mind'):  # cross-check against the 109c table columns
            assert NEW[t][f'{ru}_{rd}']==NB[t][f'{ru}_{rd}'], ('table col differs',t,ru,rd,NEW[t][f'{ru}_{rd}'],NB[t][f'{ru}_{rd}'])
# merged statuses
def merged(ru,rd,t):
    return NEW[t][f'{ru}_{rd}'] if t in NEW else P['P1-b8'][t][f'{ru}_{rd}']
for t in T:
    assert merged('m014','rs',t)==PM[t]['main'], ('rs main mismatch',t,merged('m014','rs',t),PM[t]['main'])
    exp_i=PM[t]['main_indep']
    assert merged('mind','rs',t)==exp_i, ('rs indep mismatch',t,merged('mind','rs',t),exp_i)
for t in T:
    if t not in NEW: assert PM[t]['source']=='old', t
    else: assert PM[t]['source']=='rerun', t
print('duplicate video_ids (identical but wall_s):',sorted(DUPS))
print('CHECKS: picks==table seed (20); rerun statuses==109c table columns; merged rs == read109c per_task_merged main and main_indep (100); duplicate rows identical')
# merged readings through read081b's cell
out.clear(); print('== NEW (merged 100; Ours side unchanged)')
def _p(f):
    print('\n'.join(cap(f)))
def new_lines():
  for rd in ('raw','rt','rs'):
    cell(f'recon-b8/m014/{rd}',lambda t:rec[t],lambda t:merged('m014',rd,t)=='pass',T)
    cell(f'recon-b8/mind/{rd}',lambda t:reci[t],lambda t:merged('mind',rd,t)=='pass',SE)
_p(new_lines)
NEWOUT={k:dict(v) for k,v in out.items()}
pct=lambda n,d:str((Decimal(100*n)/Decimal(d)).quantize(Decimal('0.1'),ROUND_HALF_UP))
print('== rerun tasks: statuses (m014 / mind)')
for t in RR:
    o=P['P1-b8'][t]
    print(t,'seed',NB[t]['seed'],'| rs',NEW[t]['m014_rs'],'/',NEW[t]['mind_rs'],'| raw',NEW[t]['m014_raw'],'/',NEW[t]['mind_raw'],'| rt',NEW[t]['m014_rt'],'/',NEW[t]['mind_rt'],'| old raw',o['m014_raw'],'/',o['mind_raw'])
print('== summary pass counts')
for rd in ('raw','rt'):
    for ru,n in (('m014',100),('mind',80)):
        k=f'recon-b8/{ru}/{rd}'; print(k,'old',OLDOUT[k]['b_n'],'new',NEWOUT[k]['b_n'],'of',n,'pct new',pct(NEWOUT[k]['b_n'],n),'| Ours',NEWOUT[k]['a_n'])
json.dump(dict(old=OLDOUT,new=NEWOUT,rerun_statuses={t:dict(NEW[t],seed=NB[t]['seed'],kind=NB[t]['kind'],mask_rejected=NB[t]['mask_rejected']) for t in RR},
  pct_new={f'{ru}/{rd}':pct(NEWOUT[f'recon-b8/{ru}/{rd}']['b_n'],n) for rd in ('raw','rt') for ru,n in (('m014',100),('mind',80))},checks='all asserts passed'),open('sens_post109c.json.tmp','w'),indent=1)
os.replace('sens_post109c.json.tmp','sens_post109c.json')
