import json,numpy as np,sys
P=(__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + '/exp/results/EXP-067b/readout/per_task.jsonl')
rows=[json.loads(l) for l in open(P)]
def ci(x,order):
    x=np.asarray(x,float); n=len(x); rng=np.random.default_rng(0)
    idx=rng.integers(0,n,size=(10000,n)); m=x[idx].mean(1)
    return x.mean(), np.percentile(m,2.5), np.percentile(m,97.5)
out={}
for order in ['file','sorted']:
    R=rows if order=='file' else sorted(rows,key=lambda r:r['task_id'])
    A=np.array([r['A_m014_pass'] for r in R],float)
    for k in ['root8_m014_pass','root1_m014_pass','rootstop8_m014_pass']:
        B=np.array([r[k] for r in R],float); out[(order,k)]=(int(A.sum()),int(B.sum()))+ci(A-B,order)
    S=np.array([r['S8_m014_pass'] for r in R],float); B=np.array([r['root8_m014_pass'] for r in R],float)
    out[(order,'root8-S8')]=(int(B.sum()),int(S.sum()))+ci(B-S,order)
    b4=np.array([any(r['cand_m014_pass'][:4]) for r in R],float)
for k,v in out.items(): print(k, v[0], v[1], 'diff %.4f [%.4f, %.4f]'%v[2:])
R=rows
lay={}
for r in R: lay.setdefault(r['layer'],[]).append(r)
for l,rs in sorted(lay.items()):
    print(l, len(rs), 'A',sum(r['A_m014_pass'] for r in rs),'rootstop8',sum(r['rootstop8_m014_pass'] for r in rs),'root8',sum(r['root8_m014_pass'] for r in rs),'root1',sum(r['root1_m014_pass'] for r in rs))
print('oracle8', sum(any(r['cand_m014_pass']) for r in R))
