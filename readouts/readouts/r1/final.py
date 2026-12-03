#!/usr/bin/env python3
#: EXP-088 final recomputed numbers; Unseen comparators deduped by final_episodes.json (D-441); rng re-seeded per pair.
import json, collections, numpy as np
PV=__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK=(__import__("os").environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-088")
jl=lambda p:[json.loads(l) for l in open(p) if l.strip()]
PC=jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl"); fe=json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
CMP={"test300":{"S":"+measurement selection (Sim-only pool)","SO":"Simulation-only","R":"Reconciliation (locked)"},"unseen300":{"S":"+measurement selection (Unseen)","SO":"Simulation-only (Unseen)","R":"Reconciliation (Unseen)"},"hard76":{"SO":"Simulation-only (Hard76, 397B FP8)","R":"Reconciliation (Hard76, 397B FP8)"}}
V=json.load(open(f"{PV}/readouts/readouts/r1/vec.json")); res={}
def boot(x,y,B=10000):
    rng=np.random.default_rng(0); d=x-y; n=len(d); s=d[rng.integers(0,n,(B,n))].mean(1)
    return dict(a=round(x.mean()*100,2),b=round(y.mean()*100,2),diff=round(d.mean()*100,2),lo=round(float(np.percentile(s,2.5))*100,2),hi=round(float(np.percentile(s,97.5))*100,2),only_a=int(((x==1)&(y==0)).sum()),only_b=int(((x==0)&(y==1)).sum()))
def vec(sp,key,T,f="pass_e"):
    g=collections.defaultdict(list)
    for r in PC:
        if r["split"]==sp and r["row"]==CMP[sp][key] and r["video"]: g[r["task"]].append(r)
    o=[]
    for t in T:
        rs=g.get(t,[])
        if len(rs)>1:
            ep=fe[f"{t}|simonly"]["episode_id"]; rs=[r for r in rs if r["episode"]==ep]; assert len(rs)==1,(t,ep)
        o.append(float(bool(rs[0][f])) if rs else 0.0)
    return np.array(o)
for sp in CMP:
    T=V[sp]["T"]; pe=np.array(V[sp]["pe"]); pm=np.array(V[sp]["pm"]); r={}
    for k in CMP[sp]:
        r[f"pick-{k}.e"]=boot(pe,vec(sp,k,T)); r[f"pick-{k}.m"]=boot(pm,vec(sp,k,T,"m014_pass"))
    if "S" in CMP[sp]:
        r["R-S.e"]=boot(vec(sp,"R",T),vec(sp,"S",T)); r["S-SO.e"]=boot(vec(sp,"S",T),vec(sp,"SO",T)); r["R-S.m"]=boot(vec(sp,"R",T,"m014_pass"),vec(sp,"S",T,"m014_pass"))
    r["R-SO.e"]=boot(vec(sp,"R",T),vec(sp,"SO",T)); res[sp]=r
    for k,v in r.items(): print(sp,k,v)
json.dump(res,open(f"{PV}/readouts/readouts/r1/final.json","w"),indent=1)
# merged 600 descriptive, not registered
T=V["test300"]["T"]+V["unseen300"]["T"]
pe=np.array(V["test300"]["pe"]+V["unseen300"]["pe"]); s=np.concatenate([vec("test300","S",V["test300"]["T"]),vec("unseen300","S",V["unseen300"]["T"])]); print("merged600 pick-S.e",boot(pe,s))
