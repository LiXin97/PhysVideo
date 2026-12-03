#!/usr/bin/env python3
#: delivered program wrong: replay a delivery rule on recorded episodes. Read only.
# For each task whose delivered program misses the hidden targets in simulation: is there an earlier clip in the episode whose program meets them, and did that clip pass the gate / m0.1.4?
import json, os, sys, collections, importlib.util, numpy as np, glob
PV=os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK=os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
sys.path.insert(0,PV+""); sys.argv=['x']
from srm.consts import PRIMARY
from srm.tolerance import within
sp_=importlib.util.spec_from_file_location("s88",f"{PV}/tools/exp088/select88.py"); S=importlib.util.module_from_spec(sp_); sp_.loader.exec_module(S)
jl=lambda p:[json.loads(l) for l in open(p) if l.strip()]
def hidden(t): return json.load(open(f"{PV}/data/physspec/v1/hidden/{t.split('-')[1]}/{t}.json"))
def prog_ok(ed,sid,t):
    ref=hidden(t); kq=ref["key_quantities"]; sim=json.load(open(f"{ed}/sims/{sid}.json"))
    return all(within(q,(sim.get("key_quantities") or {}).get(q),kq[q]) for q in PRIMARY[ref["phenomenon"]])
PC=jl(f"{PV}/exp/results/EXP-083/per_clip_m014.jsonl")
def run(sp,row,base):
    R={r["task"]:r for r in PC if r["split"]==sp and r["row"]==row and r["video"]}
    wrong=[t for t,r in R.items() if r["category"]=="program_wrong"]
    plan={json.loads(l)["task"]:json.loads(l) for l in open(f"{CK}/EXP-088/{base}/plan.jsonl")}
    o=collections.Counter(); rows=[]
    for t in sorted(wrong):
        ed=plan[t]["orig_episode_dir"]; st=json.load(open(ed+"/state.json")); vids=list(st["videos"]); V=st["videos"]
        fin=st["final_video_id"]; meas={v:V[v].get("measure") for v in vids}; gate={v:V[v].get("gate") for v in vids}
        info=[]
        for k,v in enumerate(vids):
            try: ok=prog_ok(ed,V[v]["sim_id"],t)
            except Exception as e: ok=None
            c=S.cand(t,v,k,meas,gate)
            info.append(dict(v=v[-3:],prog=ok,gate=bool(c["gate"]),m=bool(c["pass"]),seq=k))
        fin_i=vids.index(fin)
        right=[i for i in info if i["prog"]]
        o["tasks"]+=1
        o["delivered m014 pass"]+=int(info[fin_i]["m"])
        o["any clip right program"]+=int(bool(right))
        o["right program and gate"]+=int(any(i["gate"] for i in right))
        o["right program, gate and m014 pass"]+=int(any(i["gate"] and i["m"] for i in right))
        o["first clip right program"]+=int(bool(info and info[0]["prog"]))
        o["first clip right, later wrong (loop moved it)"]+=int(bool(info[0]["prog"] and not info[fin_i]["prog"]))
        rows.append((t,len(vids),fin[-3:],"".join("R" if i["prog"] else "w" for i in info),"".join("M" if i["m"] else "." for i in info),"".join("G" if i["gate"] else "." for i in info)))
    print("==",sp,row,dict(o))
    for x in rows: print("  ",*x)
    return rows
run("test300","Reconciliation (locked)","test300")
run("hard76","Reconciliation (Hard76, 397B FP8)","hard76")
