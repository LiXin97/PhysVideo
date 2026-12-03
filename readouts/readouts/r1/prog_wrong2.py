#!/usr/bin/env python3
#: do the right-program clips of the 21 test tasks have tracks in a cache or an mp4? Which clip would a delivery rule choose?
import json, glob, os, sys, collections, importlib.util
PV=os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK=os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
sys.path.insert(0,PV+""); sys.argv=['x']
from srm.consts import PRIMARY
from srm.tolerance import within
jl=lambda p:[json.loads(l) for l in open(p) if l.strip()]
def hidden(t): return json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json"))
def prog_ok(ed,sid,t):
    ref=hidden(t); kq=ref["key_quantities"]; sim=json.load(open(f"{ed}/sims/{sid}.json"))
    return all(within(q,(sim.get("key_quantities") or {}).get(q),kq[q]) for q in PRIMARY[ref["phenomenon"]])
PC=jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl")
R={r["task"]:r for r in PC if r["split"]=="test300" and r["row"]=="Reconciliation (locked)" and r["video"]}
wrong=sorted(t for t,r in R.items() if r["category"]=="program_wrong")
plan={json.loads(l)["task"]:json.loads(l) for l in open(f"{CK}/EXP-088/test300/plan.jsonl")}
need={}
for t in wrong:
    ed=plan[t]["orig_episode_dir"]; st=json.load(open(ed+"/state.json")); V=st["videos"]; vids=list(V)
    right=[v for v in vids if prog_ok(ed,V[v]["sim_id"],t)]
    need[t]=dict(right=right,last=right[-1] if right else None,sim=V[right[-1]]["sim_id"] if right else None,ed=ed)
all_right=sorted({v for d in need.values() for v in d["right"]}); print("tasks with a right clip",sum(1 for d in need.values() if d["right"]),"right clips",len(all_right))
idx=json.load(open(f"{CK}/EXP-088/mp4_index_orig.json")); print("mp4 index type",type(idx).__name__,"size",len(idx))
print("right clips in mp4 index",sum(1 for v in all_right if v in idx),"last right in mp4 index",sum(1 for d in need.values() if d["last"] in idx))
caches=glob.glob(f"{CK}/EXP-083/remeasure*/out_*.jsonl")+glob.glob(f"{CK}/EXP-087/**/out_*.jsonl",recursive=True)+glob.glob(f"{CK}/EXP-088/test300/estage*/out_*.jsonl")
print("cache files",len(caches)); hit={}
want=set(all_right)
for f in caches:
    try:
        for l in open(f):
            if '"video_id"' not in l: continue
            for_v=l[:400]
            i=l.find('"video_id"'); vid=l[i+11:i+90].split('"')[1] if i>=0 else None
            if vid in want:
                d=json.loads(l)
                if d.get("tracks_px"): hit[vid]=f
    except Exception as e: pass
print("right clips with tracks in cache",len(hit),"last right with tracks",sum(1 for d in need.values() if d["last"] in hit))
json.dump(need,open(f"{PV}/readouts/readouts/r1/prog_wrong_need.json","w"),indent=0)
for t,d in need.items(): print(t,d["last"][-3:] if d["last"] else None, d["last"] in idx if d["last"] else None, d["last"] in hit if d["last"] else None, len(d["right"]))
