import json,glob,collections
PV=(__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + '/'); CK=(__import__("os").environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + '/'); E=CK+'EXP-004/'
jl=lambda f:[json.loads(l) for l in open(f) if l.strip()]
def load(p):
    out={}
    for f in glob.glob(p):
        for x in jl(f): out[x['video_id']]=x
    return out
def cmp(tag,rows,names,M):
    same=dif=noq=0;ex=[]
    S={s:{r['task_id']:r for r in jl(f"{E}{names%s}/scores.jsonl")} for s in range(3)}
    for r in rows:
        if r['video'] not in M: continue
        s=int(r['row'].split(' s')[1][0]); pq=S[s][r['task']].get('per_quantity') or {}
        qq=M[r['video']].get('quantities') or {}
        if not pq: noq+=1; continue
        bad=[]
        for k,v in pq.items():
            a=v.get('measured'); b=(qq.get(k) or {}).get('value')
            if (a is None)!=(b is None): bad.append((k,a,b))
            elif a is not None and float(f'{float(b):.4g}')!=float(f'{float(a):.4g}'): bad.append((k,a,round(b,5)))
        if bad: dif+=1; ex.append((r['video'],r['category'],bad))
        else: same+=1
    print(tag,'clips same',same,'differ',dif,'no per_quantity',noq); print('  ',ex[:6]); print('   status/None flips',sum(1 for e in ex if any(x[1] is None or x[2] is None for x in e[2])))
V=jl(PV+'exp/results/EXP-092/per_clip_e_vlmB.jsonl'); Rw=[r for r in jl(PV+'exp/results/EXP-083/per_clip_m014.jsonl') if '27B R2 s' in r['row'] and 'Hard76' in r['row']]
cmp('vlmB re-measure vs eval',V,'e45t0-vlmB_s%d',load(CK+'EXP-092/e_vlmB/remeasure/out_*.jsonl'))
M2=load(CK+'EXP-083/remeasure_r2/out_*.jsonl'); M2.update(load(CK+'EXP-083/rerender_meas/out_*.jsonl'))
cmp('R2 remeasure_r2 + rerender vs eval',Rw,'e45t0-r2_s%d',M2)

import json
x=M2['C2-sel-0020-restricted-e89cc3-v01']; print('rerender clip remeasure',{k:v.get('value') for k,v in x['quantities'].items()}); sc={r['task_id']:r for r in jl(E+'e45t0-r2_s1/scores.jsonl')}['C2-sel-0020']; print('  eval',{k:v.get('measured') for k,v in sc['per_quantity'].items()},'pass',sc['pass'],'gate',sc['gate_pass'])
