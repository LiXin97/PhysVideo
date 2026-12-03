#!/usr/bin/env python3
# 2026-11-05: Tab. 4 simulation-only rows vs reconciliation: simulation count actually used, per block. Descriptive, zero GPU (asked by the authors before the card).
import json, os, glob, collections, numpy as np
PV=os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK=os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
jl=lambda p:[json.loads(l) for l in open(p) if l.strip()]
A=jl(PV+"/exp/results/EXP-083/per_clip_m014.jsonl"); H=jl(PV+"/exp/results/EXP-083/per_clip_hard76_bf16.jsonl"); M=jl(PV+"/exp/results/EXP-089/per_clip_main.jsonl")
rows=collections.OrderedDict()
def add(name,src,row,split=None):
    rows[name]=[r for r in src if r["row"]==row and (split is None or r["split"]==split)]
add("test Sim-only",A,"Simulation-only"); add("test Recon",A,"Reconciliation (locked)")
add("Unseen Sim-only",A,"Simulation-only (Unseen)"); add("Unseen Recon",A,"Reconciliation (Unseen)")
add("Hard76 Sim-only bf16",H,"Simulation-only (Hard76, 397B bf16)"); add("Hard76 Recon bf16",H,"Reconciliation (Hard76, 397B bf16)")
add("t89hs Sim-only",M,"Simulation-only (t89hs, 397B FP8)"); add("t89hs Recon",M,"Reconciliation locked (t89hs, 397B FP8)")
add("Opus sim-only test",A,"Claude Code+Opus 5.5 (sim-only)"); add("Opus locked test",A,"Claude Code+Opus 5.5 (locked)"); add("astra loop test",A,"Codex+astra")
from concurrent.futures import ThreadPoolExecutor as TP
EXPS={"test Sim-only":"EXP-002","test Recon":"EXP-032","Unseen Sim-only":"EXP-052","Unseen Recon":"EXP-052","Hard76 Sim-only bf16":"EXP-061","Hard76 Recon bf16":"EXP-061","t89hs Sim-only":"EXP-089","t89hs Recon":"EXP-089","Opus sim-only test":"EXP-007g","Opus locked test":"EXP-007g","astra loop test":"EXP-007g"}
def roots(ep,exp):
    return glob.glob(f"{CK}/{exp}/*/episodes/{ep}")+glob.glob(f"{CK}/{exp}/*/*/episodes/{ep}")
def one(a):
    r,hint=a
    for d in hint:
        p=f"{d}/{r['episode']}"
        if os.path.isdir(p):
            try: b=json.load(open(p+"/bill.json"))
            except Exception: b={}
            st=json.load(open(p+"/state.json")) if not b.get("n_sims") else {}
            return dict(ns=b.get("n_sims",len(st.get("sims") or [])),turns=b.get("turns") or 0,end=b.get("finished_by"))
    return None
for name,rs in rows.items():
    uniq={r["task"]:r for r in rs}; rs=list(uniq.values()); hint=[]
    for r in rs[:1]+rs[len(rs)//2:len(rs)//2+1]+rs[-1:]:
        for g in roots(r["episode"],EXPS[name])[:2]:
            d=os.path.dirname(g)
            if d not in hint: hint.append(d)
    with TP(16) as tp: out=list(tp.map(one,[(r,hint) for r in rs]))
    got=[o for o in out if o]; a=np.array([o["ns"] for o in got],float); e=collections.Counter(o["end"] for o in got)
    print(f"{name:24s} n={len(a):3d} miss={len(out)-len(got)} n_sims mean {a.mean():5.2f} med {np.median(a):4.1f} max {a.max():3.0f} | turns mean {np.mean([o['turns'] for o in got]):5.1f} | >7 sims {int((a>7).sum())} | dirs {[os.path.relpath(h,CK).split('/episodes')[0] for h in hint][:3]} | ends {e.most_common(3)}",flush=True)
