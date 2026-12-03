#!/usr/bin/env python3
#: independent recheck of EXP-088 readout (Unseen Sim-only / S_best8_m deduped by final_episodes.json).
import json, collections, numpy as np, os
PV=os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK=(os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-088")
jl=lambda p:[json.loads(l) for l in open(p) if l.strip()]
PC=jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl")
print("per_clip keys", sorted(PC[0].keys()))
CMP={"test300":{"S":"+measurement selection (Sim-only pool)","SO":"Simulation-only","R":"Reconciliation (locked)"},
"unseen300":{"S":"+measurement selection (Unseen)","SO":"Simulation-only (Unseen)","R":"Reconciliation (Unseen)"},
"hard76":{"SO":"Simulation-only (Hard76, 397B FP8)","R":"Reconciliation (Hard76, 397B FP8)"}}
for sp,d in CMP.items():
    for k,row in d.items():
        g=collections.Counter(r["task"] for r in PC if r["split"]==sp and r["row"]==row)
        gv=collections.Counter(r["task"] for r in PC if r["split"]==sp and r["row"]==row and r["video"])
        print(sp,k,row,"tasks",len(g),"with video",len(gv),"multi-row tasks",sum(1 for v in gv.values() if v>1))
def boot(x,y,B=10000):
    rng=np.random.default_rng(0); d=x-y; n=len(d); s=d[rng.integers(0,n,(B,n))].mean(1)
    return dict(mine=round(x.mean()*100,2),other=round(y.mean()*100,2),diff=round(d.mean()*100,2),lo=round(np.percentile(s,2.5)*100,2),hi=round(np.percentile(s,97.5)*100,2),n=n,mo=int(((x==1)&(y==0)).sum()),oo=int(((x==0)&(y==1)).sum()))
fe=json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
print("final_episodes type",type(fe).__name__, (list(fe.keys())[:6] if isinstance(fe,dict) else fe[:1]))
V={}
for sp in CMP:
    plan={json.loads(l)["task"]:json.loads(l) for l in open(f"{CK}/{sp}/plan.jsonl")}; T=sorted(plan); picks=json.load(open(f"{CK}/{sp}/picks.json")); pc={}
    rows=jl(f"{CK}/{sp}/estage/per_clip.jsonl")
    c=collections.Counter(r["task"] for r in rows); dup=[t for t,v in c.items() if v>1]
    for r in rows: pc[r["task"]]=r
    pe=np.zeros(len(T)); pm=np.zeros(len(T)); nopick=0; shamis=0
    for i,t in enumerate(T):
        pk=picks.get(t) or {}; r=pc.get(t)
        if not pk.get("pick"): nopick+=1; continue
        if r and r.get("video") and pk.get("pick") and os.path.basename(str(r.get("video")))!=os.path.basename(str(pk.get("pick"))) and r.get("video_id")!=pk.get("pick"): shamis+=1
        pe[i]=float(bool(r and r.get("category")=="follows" and pk.get("gate"))); pm[i]=float(bool(pk.get("pass_m014_gated")))
    V[sp]=dict(T=T,pe=pe,pm=pm)
    print(sp,"T",len(T),"nopick",nopick,"estage rows",len(rows),"dup",len(dup),"pick-row mismatch",shamis,"sample pick",{k:(v if not isinstance(v,(list,dict)) else '...') for k,v in list((picks[T[0]] or {}).items())[:14]})
    print(" per_clip sample keys",sorted(rows[0].keys())[:30])
json.dump({k:{"T":v["T"],"pe":v["pe"].tolist(),"pm":v["pm"].tolist()} for k,v in V.items()},open(f"{PV}/readouts/readouts/r1/vec.json","w"))
