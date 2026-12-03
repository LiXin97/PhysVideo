#!/usr/bin/env python3
#: EXP-088 recheck: dedup Unseen comparators, cross-check estage against 083b on delivered originals, category breakdown.
import json, collections, numpy as np, hashlib, os
PV=os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK=(os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>") + "/EXP-088")
jl=lambda p:[json.loads(l) for l in open(p) if l.strip()]
PC=jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl")
fe=json.load(open(f"{PV}/exp/results/EXP-052/offline/final_episodes.json"))
CMP={"test300":{"S":"+measurement selection (Sim-only pool)","SO":"Simulation-only","R":"Reconciliation (locked)"},
"unseen300":{"S":"+measurement selection (Unseen)","SO":"Simulation-only (Unseen)","R":"Reconciliation (Unseen)"},
"hard76":{"SO":"Simulation-only (Hard76, 397B FP8)","R":"Reconciliation (Hard76, 397B FP8)"}}
V=json.load(open(f"{PV}/readouts/readouts/r1/vec.json"))
def boot(x,y,B=10000):
    rng=np.random.default_rng(0); d=x-y; n=len(d); s=d[rng.integers(0,n,(B,n))].mean(1)
    return f"{x.mean()*100:.2f} vs {y.mean()*100:.2f}  diff {d.mean()*100:+.2f} [{np.percentile(s,2.5)*100:+.2f},{np.percentile(s,97.5)*100:+.2f}] only {int(((x==1)&(y==0)).sum())}/{int(((x==0)&(y==1)).sum())}"
def row_vec(sp,key,T,field="pass_e"):
    rows=[r for r in PC if r["split"]==sp and r["row"]==CMP[sp][key] and r["video"]]
    g=collections.defaultdict(list)
    for r in rows: g[r["task"]].append(r)
    out=[];dd=[]
    for t in T:
        if t not in g: out.append(0.0); continue
        rs=g[t]
        if len(rs)>1:
            ep=fe.get(f"{t}|simonly"); ep=ep if isinstance(ep,str) else (ep.get("episode") if isinstance(ep,dict) else ep)
            pick=[r for r in rs if ep and (r.get("episode")==ep or os.path.basename(str(r.get("episode")))==os.path.basename(str(ep)))]
            dd.append((t,str(ep)[-60:],[(str(r.get("episode"))[-40:],r.get(field)) for r in rs],len(pick)))
            rs=pick or rs[:1]
        out.append(float(bool(rs[0][field])))
    return np.array(out),dd,g
for sp in CMP:
    T=V[sp]["T"]; pe=np.array(V[sp]["pe"]); pm=np.array(V[sp]["pm"])
    print("==",sp,"Recon+pick e",round(pe.mean()*100,2),"m014",round(pm.mean()*100,2))
    for k in CMP[sp]:
        o,dd,g=row_vec(sp,k,T); om,_,_=row_vec(sp,k,T,"m014_pass")
        print(f" {k:3s} e: {boot(pe,o)}"); print(f"     m014: {boot(pm,om)}")
        if dd: print("   dedup:",dd)
        cat=collections.Counter(rs[0].get("category") for rs in g.values()); print("   cats",dict(cat))
    if "S" in CMP[sp]:
        oS,_,_=row_vec(sp,"S",T); oR,_,_=row_vec(sp,"R",T); oSO,_,_=row_vec(sp,"SO",T)
        print(" Recon-S e:",boot(oR,oS)); print(" S-SO e:",boot(oS,oSO)); print(" Recon-SO e:",boot(oR,oSO))
    else:
        oR,_,_=row_vec(sp,"R",T); oSO,_,_=row_vec(sp,"SO",T); print(" Recon-SO e:",boot(oR,oSO))
    # cross-check: delivered-original picks, same clip, 083b category vs estage category
    picks=json.load(open(f"{CK}/{sp}/picks.json")); est={r["task"]:r for r in jl(f"{CK}/{sp}/estage/per_clip.jsonl")}
    gR={r["task"]:r for r in PC if r["split"]==sp and r["row"]==CMP[sp]["R"] and r["video"]}
    same=diff=0; ex=[]
    for t,pk in picks.items():
        if pk and pk.get("is_delivered") and t in gR and t in est:
            if est[t].get("category")==gR[t].get("category"): same+=1
            else: diff+=1; ex.append((t,est[t].get("category"),gR[t].get("category")))
    print(" delivered picks vs 083b: same",same,"diff",diff,ex[:8])
    # pick source effect
    src=collections.defaultdict(list)
    for i,t in enumerate(T):
        pk=picks.get(t) or {}
        if pk.get("pick"): src["delivered" if pk["is_delivered"] else pk["src"]].append(pe[i])
    print(" e by source",{k:(len(v),round(np.mean(v)*100,1)) for k,v in src.items()})
    gate_fail=sum(1 for t,pk in picks.items() if pk and pk.get("pick") and not pk.get("gate")); print(" picked clip gate fail",gate_fail)
