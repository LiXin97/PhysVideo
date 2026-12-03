import json,numpy as np,glob
R='exp/results/EXP-067/readout/per_task_A_S8.jsonl'
rows=[json.loads(l) for l in open(R)]
# 1) S8 pass flags vs clips.jsonl
CK=__import__("os").environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
clips={}
for l in open(f'{CK}/EXP-067/score_w/main/readout/clips.jsonl'):
    c=json.loads(l); clips[c['src_vid']]=c
mis=0; nf=0
for r in rows:
    c=clips.get(r['S8_video'])
    if c is None: nf+=1; continue
    if bool(c['m014']['pass'])!=bool(r['S8_m014_pass']) or bool(c['mind']['pass'])!=bool(r['S8_mind_pass']): mis+=1
print('S8 flags vs clips.jsonl: not_found',nf,'mismatch',mis)
# 2) S8 picks vs reselect67 table
try:
    t=json.load(open(f'{CK}/EXP-067/reselect67_table.json'))
    items=t if isinstance(t,list) else t.get('tasks',t.get('rows',list(t.values())))
    print('reselect table type',type(t).__name__, 'n',len(items) if hasattr(items,'__len__') else '?')
    if isinstance(items,list) and items and isinstance(items[0],dict): print('keys',list(items[0].keys())[:12])
except Exception as e: print('reselect read err',e)
# 3) A flags vs EXP-036 clips
cands=glob.glob(f'{CK}/EXP-036/**/clips.jsonl',recursive=True)+glob.glob('exp/results/EXP-036/**/clips.jsonl',recursive=True)
print('036 clips files',cands[:4])
# 4) bootstrap
A=np.array([r['A_m014_pass'] for r in rows],float); S=np.array([r['S8_m014_pass'] for r in rows],float)
Ai=np.array([r['A_mind_pass'] for r in rows],float); Si=np.array([r['S8_mind_pass'] for r in rows],float)
idx=np.random.default_rng(0).integers(0,57,(10000,57))
for name,a,s in [('m014',A,S),('mind',Ai,Si)]:
    d=(a-s); bs=d[idx].mean(1)
    print(name,'A',a.sum(),'S',s.sum(),'diff %.4f'%d.mean(),'pct [%.4f, %.4f]'%tuple(np.percentile(bs,[2.5,97.5])),
          'lower method:',{m:round(float(np.percentile(bs,2.5,method=m)),4) for m in ['linear','lower','higher','nearest']},
          'P(bs<=0)=%.4f'%(bs<=0).mean(),'P(bs<0)=%.4f'%(bs<0).mean())
# discordant
print('discordant m014: A only',int(((A==1)&(S==0)).sum()),'S only',int(((A==0)&(S==1)).sum()))
# 5) picks vs reselect table; A flags vs 036 clips
t=json.load(open(f'{CK}/EXP-067/reselect67_table.json'))
tab={r["task_id"]:r for r in t["rows"]}
pm=0
for r in rows:
    e=tab.get(r['task_id']) or next((v for v in tab.values() if v.get('task_id')==r['task_id']),None)
    if e is None or str(e.get('harness_s'))!=str(r['S8_s']): pm+=1
print('S8 pick s vs reselect harness_s mismatch',pm)
c36={}
for l in open('exp/results/EXP-036/score/clips.jsonl'):
    c=json.loads(l); c36.setdefault(c.get('video_id') or c.get('src_vid'),c)
k=list(c36.values())[0]; print('036 keys',list(k.keys())[:14])
am=0; anf=0
for r in rows:
    c=c36.get(r['A_video'])
    if c is None:
        c=next((v for kk,v in c36.items() if kk and r['A_video'] in kk),None)
    if c is None: anf+=1; continue
    p=c.get('m014',{}).get('pass') if isinstance(c.get('m014'),dict) else c.get('m014_pass', c.get('pass'))
    if bool(p)!=bool(r['A_m014_pass']): am+=1
print('A flags vs 036: not_found',anf,'mismatch',am)
