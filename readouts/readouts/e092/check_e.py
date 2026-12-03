import json,glob,os,collections,sys
PV=(os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + '/'); CK=(os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + '/'); E=CK+'EXP-004/'
jl=lambda f:[json.loads(l) for l in open(f) if l.strip()]
a=jl(PV+'exp/results/EXP-092/per_clip_e_vlmB.jsonl'); b=jl(PV+'readouts/readouts/e092/per_clip_e_vlmB_research.jsonl')
key=lambda r:(r['row'],r['task'])
A={key(r):r for r in a};B={key(r):r for r in b}; diff=[k for k in A if k not in B or any(A[k].get(f)!=B[k].get(f) for f in ('video','category','pass_e','subtype','window'))]
print('run_e rerun rows',len(b),'differ from runner',len(diff),diff[:2])
# final video per bill
for tag,rows,names in (('vlmB',a,'e45t0-vlmB_s%d'),('R2',[r for r in jl(PV+'exp/results/EXP-083/per_clip_m014.jsonl') if '27B R2 s' in r['row'] and 'Hard76' in r['row']],'e45t0-r2_s%d')):
    bad=0;n=0;nd=0
    for r in rows:
        s=int(r['row'].split(' s')[1][0]); bl=json.load(open(f"{E}{names%s}/episodes/{r['episode']}/bill.json")); fin=(bl.get('final') or {}).get('video_id')
        if r.get('video') in (None,'') or r['category']=='not_delivered': nd+=1; continue
        n+=1; bad+= r['video']!=fin
    print(tag,'delivered rows',n,'not_delivered',nd,'video != bill final',bad)
# R2: which out dir and which commit for each measured clip
R2=[r for r in jl(PV+'exp/results/EXP-083/per_clip_m014.jsonl') if '27B R2 s' in r['row'] and 'Hard76' in r['row'] and r['category'] not in('not_delivered',)]
src=collections.defaultdict(dict)
for d in ('remeasure_r2','remeasure','rerender_meas','remeasure_unseen'):
    for f in glob.glob(f'{CK}EXP-083/{d}/out_*.jsonl'):
        for x in jl(f): src[x['video_id']][d]=x
cnt=collections.Counter(); ks=collections.Counter(); cm=collections.Counter()
for r in R2:
    ds=src.get(r['video'],{}); cnt[tuple(sorted(ds))]+=1
    for d,x in ds.items():
        for k in x:
            if 'commit' in k.lower(): cm[(d,k,x[k])]+=1
print('R2 clips',len(R2),'by source',dict(cnt)); print('commit fields',dict(cm))
print('rerender clip rows:',[(r['row'],r['task'],r['video'],r['category']) for r in R2 if 'rerender_meas' in src.get(r['video'],{})])
print('no-source clips:',[(r['row'],r['video'],r['category']) for r in R2 if not src.get(r['video'])])
x=next(iter(src.values()));x=next(iter(x.values())); print('row keys',sorted(x.keys()))
