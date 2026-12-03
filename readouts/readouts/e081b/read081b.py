#!/usr/bin/env python3
# 2026-11-05: EXP-081b readout (EXP-081 sec. 5, EXP-081b sec. 3, D-338, D-423, D-448, D-473 + note 2). Pairs the authors' per-task table with the Table 4 Reconciliation and Simulation-only rows.
import json,collections
import numpy as np
CK=__import__("os").environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>"); PV=__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>")
jl=lambda p:[json.loads(l) for l in open(p) if l.strip()]
R=jl(PV+'/exp/results/EXP-081b/table/per_task.jsonl')
P={a:{r['task']:r for r in R if r['arm']==a} for a in ('P1','P1-b8')}
T=sorted(P['P1']); assert len(T)==100 and set(P['P1'])==set(P['P1-b8'])
tl={l.strip().split('/')[-1].replace('.json','') for l in open(PV+'/exp/queue/EXP-078_tasks.txt') if l.strip()}
assert tl==set(T)
SE=[t for t in T if not t.startswith('C3')]; assert len(SE)==80
rs=jl(CK+'/EXP-032/e32-test-restricted-b8/scores.jsonl'); rec={r['task_id']:bool(r['pass']) for r in rs}; assert len(rs)==300
sm=jl(CK+'/EXP-002/test-sim_only/scores.jsonl'); sim={r['task_id']:bool(r['pass']) for r in sm}; assert len(sm)==300
M=json.load(open(PV+'/exp/results/EXP-032/mind_006c_v2/per_task_b16_b4_b8_vlm_b8.json'))['per_task']
reci={t:bool(v['A-locked-b8']['mind']) for t,v in M.items()}; assert sum(reci.values())==146
b=json.load(open(PV+'/exp/results/EXP-006c/per_task.json'))['per_task']
simi={t:bool(v['sim_only']['mind']) for t,v in b.items()}
def boot(x):
    x=np.asarray(x,float); rng=np.random.default_rng(0); n=len(x)
    m=x[rng.integers(0,n,(10000,n))].mean(1)
    return round(100*x.mean(),2),[round(100*v,2) for v in np.percentile(m,[2.5,97.5])]
def passf(arm,ruler,rd,asm=False):
    k=f'{ruler}_{rd}'+('_as_measured' if asm else '')
    return lambda t:P[arm][t][k]=='pass'
out={}
def cell(name,a,bf,Tm):
    x=np.array([a(t) for t in Tm],float); y=np.array([bf(t) for t in Tm],float)
    d,c=boot(x-y); r=dict(n=len(Tm),a=round(100*x.mean(),2),b=round(100*y.mean(),2),diff=d,ci=c,a_n=int(x.sum()),b_n=int(y.sum()))
    out[name]=r; print(f"{name}: n={len(Tm)} {x.sum():.0f} vs {y.sum():.0f} ({r['a']} vs {r['b']}) diff {d} {c}"); return r
print('== main: Recon - P1-b8 (D-338 line: m0.1.4 >=15 and lo>0, m-ind lo>0)')
for rd in ('rs','raw','rt'):
    m=cell(f'recon-b8/m014/{rd}',lambda t:rec[t],passf('P1-b8','m014',rd),T)
    i=cell(f'recon-b8/mind/{rd}',lambda t:reci[t],passf('P1-b8','mind',rd),SE)
    print('   line',rd,'MET' if m['diff']>=15 and m['ci'][0]>0 and i['ci'][0]>0 else 'NOT MET')
print('== report only')
for rd in ('rs','raw','rt'):
    cell(f'recon-p1/m014/{rd}',lambda t:rec[t],passf('P1','m014',rd),T)
    cell(f'recon-p1/mind/{rd}',lambda t:reci[t],passf('P1','mind',rd),SE)
    cell(f'b8-p1/m014/{rd}',passf('P1-b8','m014',rd),passf('P1','m014',rd),T)
    cell(f'b8-p1/mind/{rd}',passf('P1-b8','mind',rd),passf('P1','mind',rd),SE)
    cell(f'sim-b8/m014/{rd}',lambda t:sim[t],passf('P1-b8','m014',rd),T)
    cell(f'sim-b8/mind/{rd}',lambda t:simi[t],passf('P1-b8','mind',rd),SE)
cell('recon-sim/m014',lambda t:rec[t],lambda t:sim[t],T); cell('recon-sim/mind',lambda t:reci[t],lambda t:simi[t],SE)
print('== D-423 (1): mask-rejected clips as measured')
for rd in ('rs','raw','rt'):
    cell(f'recon-b8/m014/{rd}/asm',lambda t:rec[t],passf('P1-b8','m014',rd,True),T)
    cell(f'recon-b8/mind/{rd}/asm',lambda t:reci[t],passf('P1-b8','mind',rd,True),SE)
print('== sensitivity lists (both arms drop)')
one=P['P1-b8']
S1=[t for t in T if not one[t]['s1_drop']]; S2=[t for t in T if not one[t]['s2_drop']]; S3=[t for t in T if not one[t]['s3_drop']]
print('dropped',100-len(S1),100-len(S2),100-len(S3))
sup=['P1-test-0029','P1-test-0032']; S1b=[t for t in S1 if t not in sup]
for nm,L in (('S1',S1),('S2',S2),('S3',S3),('S1+support',S1b)):
    for rd in ('rs','raw','rt'):
        m=cell(f'{nm}/recon-b8/m014/{rd}',lambda t:rec[t],passf('P1-b8','m014',rd),L)
        i=cell(f'{nm}/recon-b8/mind/{rd}',lambda t:reci[t],passf('P1-b8','mind',rd),[t for t in L if t in SE])
print('== bound: every crashed task passes (not a registered bound; crashes are program failures, for scale only)')
cr=lambda t:one[t]['kind']!='ok'
print('crashed',sum(cr(t) for t in T),'mask rejected',sum(one[t]['m014_rs']=='mask_reject_clip' for t in T))
print('Recon pass among crashed',sum(rec[t] for t in T if cr(t)),'m-ind',sum(reci[t] for t in SE if cr(t)),'of',sum(cr(t) for t in SE))
cell('bound crash=pass m014 rs',lambda t:rec[t],lambda t:one[t]['m014_rs']=='pass' or cr(t),T)
cell('bound crash=pass mind rs',lambda t:reci[t],lambda t:one[t]['mind_rs']=='pass' or cr(t),SE)
print('== table cells')
for arm in ('P1','P1-b8'):
    c=collections.Counter(P[arm][t]['m014_rs'] for t in T); ca=collections.Counter(P[arm][t]['m014_rs_as_measured'] for t in T)
    print(arm,'m014 rs',dict(c),'as measured',dict(ca),'calls mean',np.mean([P[arm][t]['gen_calls'] for t in T]),'calls on tasks with clip',np.mean([P[arm][t]['gen_calls'] for t in T if not cr(t)]))
    print(arm,'mind rs',dict(collections.Counter(P[arm][t]['mind_rs'] for t in SE)))
print('== by family, P1-b8 m0.1.4 rs main / Recon')
fam=collections.defaultdict(collections.Counter)
for t in T:
    fam[t[:2]][one[t]['m014_rs']]+=1; fam[t[:2]]['recon_pass']+=rec[t]; fam[t[:2]]['n']+=1
for k,v in sorted(fam.items()): print(k,dict(v))
print('== m-ind passes vs Recon')
for arm in ('P1','P1-b8'):
    for rd in ('rs','raw','rt'):
        L=[t for t in SE if P[arm][t][f'mind_{rd}']=='pass']; print(arm,rd,[(t,'recon_mind' if reci[t] else 'recon_mind_fail') for t in L])
print('tasks only b8 passes m-ind and Recon fails, rs',sum(one[t]['mind_rs']=='pass' and not reci[t] for t in SE))
json.dump(out,open(PV+'/readouts/readouts/e081b/read081b.json.tmp','w'),indent=1)
import os; os.replace(PV+'/readouts/readouts/e081b/read081b.json.tmp',PV+'/readouts/readouts/e081b/read081b.json')
