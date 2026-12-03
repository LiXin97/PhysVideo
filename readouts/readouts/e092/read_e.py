#!/usr/bin/env python3
# 2026-11-05: EXP-092 e of vlmB, rule D-498 + add. 1, written before any R2 - vlmB e number was computed (the authors' per-seed vlmB follows counts were already seen).
# Descriptive only: does not change Tab. 4 or the sec. 5 conclusion of EXP-092.
# e = run_e verdict AND gate g0.1 (same as tools/exp083/readout.py:64, R2 rows of EXP-083/per_clip_m014.jsonl); the vlmB file only has the raw verdict, so its gate comes from scores.jsonl gate_pass.
# Legality = also common_ok of tools/exp008/label.py (delivered, gate, S == 0, agent ok), as in F_meas. Three seeds averaged per task, fixed denominator 76, technical / missing = fail.
# Task-paired bootstrap 10,000, default_rng(0), 95 %, reset per pair, order of tasks_76.txt (as read.py).
import json,os,collections,glob,numpy as np
PV=(os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + '/'); CK=(os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + '/'); E=CK+'EXP-004/'
ts=[os.path.basename(l.strip())[:-5] for l in open(CK+'EXP-045t0/tasks_76.txt') if l.strip()]; assert len(ts)==76 and len(set(ts))==76
jl=lambda f:[json.loads(l) for l in open(f) if l.strip()]
lab={}
for r in jl(PV+'readouts/readouts/e092/labels_e/rollouts.jsonl'): assert (r['run'],r['task_id']) not in lab; lab[(r['run'],r['task_id'])]=r
old={(r['run'],r['task_id']):r for r in jl(PV+'exp/results/EXP-045/t0/labels/rollouts.jsonl') if 'r2_s' in r['run']}
d=[k for k in old if any(old[k][f]!=lab[k][f] for f in ('episode_id','delivered','gate_pass','common_ok','F_meas','illegal_S'))]; print('R2 relabel vs EXP-045 labels: rows',len(old),'differ',len(d),d[:3])
def scores(run):
    by={r['task_id']:r for r in jl(f'{E}{run}/scores.jsonl')}; assert set(by)==set(ts),run; return by
vr=jl(PV+'exp/results/EXP-092/per_clip_e_vlmB.jsonl'); rr=[r for r in jl(PV+'exp/results/EXP-083/per_clip_m014.jsonl') if '27B R2 s' in r['row'] and 'Hard76' in r['row']]
print('rows vlmB',len(vr),'R2',len(rr)); out={}
for g,rows,tag in (('vlmB',vr,'vlmB'),('R2',rr,'r2')):
    M={k:[] for k in ('raw','e','e_legal','F_meas','prog')}
    for s in range(3):
        run=f'e45t0-{tag}_s{s}'; sc=scores(run); name=[r for r in rows if f' s{s} ' in r['row']]; by={}
        for r in name:
            assert r['task'] not in by,('dup',run,r['task']); by[r['task']]=r
        assert set(by)==set(ts),(run,len(by))
        bad=[t for t in ts if by[t]['episode']!=sc[t]['episode_id']]; print(run,'episode mismatch vs scores',len(bad),bad[:2])
        if g=='R2':
            print('  R2 pass_e == raw and gate:',all(by[t]['pass_e']==bool(by[t]['pass_e_raw'] and by[t]['gate']) for t in ts),'row gate vs scores differ',sum(bool(by[t]['gate'])!=bool(sc[t].get('gate_pass')) for t in ts if sc[t].get('delivered')))
        rawk='pass_e_raw' if g=='R2' else 'pass_e'
        raw=np.array([bool(by[t][rawk]) for t in ts],float); gate=np.array([bool(sc[t].get('gate_pass')) for t in ts],float); cok=np.array([bool(lab[(run,t)]['common_ok']) for t in ts],float); fm=np.array([bool(lab[(run,t)]['F_meas']) for t in ts],float)
        e=np.array([bool(by[t]['pass_e']) for t in ts],float) if g=='R2' else raw*gate
        M['raw'].append(raw);M['e'].append(e);M['e_legal'].append(e*cok);M['F_meas'].append(fm);M['prog'].append(np.array([by[t]['category'] not in ('program_wrong','not_delivered') for t in ts],float))
        print(f'  s{s} cats',dict(collections.Counter(by[t]["category"] for t in ts)),'raw',int(raw.sum()),'e',int(e.sum()),'e+legal',int((e*cok).sum()),'follows but gate fail',int((raw*(1-gate)).sum()),'common_ok',int(cok.sum()),'F_meas',int(fm.sum()))
    out[g]={k:np.stack(v).mean(0) for k,v in M.items()}
def boot(a,b):
    x=a-b;n=len(x);rng=np.random.default_rng(0);m=x[rng.integers(0,n,(10000,n))].mean(1)
    return dict(R2=round(a.mean()*100,2),vlmB=round(b.mean()*100,2),d=round(x.mean()*100,2),ci=[round(float(v)*100,1) for v in np.percentile(m,[2.5,97.5])],tasks=(int((a>b).sum()),int((a<b).sum()),int((a==b).sum())))
for k,lb in (('e','e (raw AND gate), no legality'),('e_legal','e AND common_ok'),('raw','raw run_e verdict, no gate'),('prog','program half (not program_wrong / not_delivered)'),('F_meas','F_meas, check')):
    print('R2 - vlmB',lb,boot(out['R2'][k],out['vlmB'][k]))
print('check: F_meas sums',{g:round(out[g]['F_meas'].sum()*3) for g in out})
# cross-check of this script against printed numbers: R2 on the 40 sealed tasks must give 61.7 (no legality, D-387) and 60.8 (legality, S14), per seed 52.5 / 70.0 / 60.0.
sel=[i for i,t in enumerate(ts) if 't43hs' in t]; assert len(sel)==40
print('check R2 t43hs40: e',round(out['R2']['e'][sel].mean()*100,2),'e+legal',round(out['R2']['e_legal'][sel].mean()*100,2),'vlmB e',round(out['vlmB']['e'][sel].mean()*100,2),'vlmB e+legal',round(out['vlmB']['e_legal'][sel].mean()*100,2))
print('program right, follows share: R2',145,'/',197,round(100*145/197,1),'vlmB',119,'/',169,round(100*119/169,1),'(R2 s0 technical row left out of 197)')
# post-hoc description (not registered, same split as D-498's m0.1.4 description): the two parts of the 76.
for name,idx in (('t43hs 40',[i for i,t in enumerate(ts) if 't43hs' in t]),('sel 36',[i for i,t in enumerate(ts) if '-sel-' in t])):
    for k in ('e','e_legal','prog'):
        print('split',name,k,boot(out['R2'][k][idx],out['vlmB'][k][idx]))
