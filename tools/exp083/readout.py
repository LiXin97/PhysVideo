""" 11-04: EXP-083b readout (spec section 4). usage: python3 -I readout.py (reads exp/results/EXP-083/{manifest_all,per_clip}.jsonl; writes readout.json, per_clip_m014.jsonl)
pass_e per clip = follow_e verdict (per_clip.jsonl) AND gate g0.1 pass of the delivered video (spec section 3: gate kept); ungated pass_e is also reported.
m0.1.4 Pass = srm.scorer.score_bill on the episode bill (the official Table-4 Pass). Task level: mean over the row's delivered clips of the task; tasks
without a delivered clip count as 0 (denominator = all assigned tasks). Paired bootstrap over tasks, 10,000 draws, default_rng(0), 95%."""
import json, os, sys, collections, numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); sys.path.insert(0, PV + "")
from srm.scorer import score_bill, hidden_ref
R = PV + "/exp/results/EXP-083"
man = [json.loads(l) for l in open(R + "/manifest_all.jsonl")] + [json.loads(l) for l in open(R + "/manifest3.jsonl")]      # manifest3 = Unseen Recon + Unseen measurement selection (D-363)
pc = {(r["row"], r["split"], r["episode"], r["video"]): r for r in map(json.loads, open(R + "/per_clip.jsonl"))}
# D-368 (11-04): EXP-057 sim-filtered 27B x3 rows ('27B sim-filtered s0-2'), same flow; manifest + per-clip live under EXP-057/e
R57 = PV + "/exp/results/EXP-057/e"
if os.path.exists(R57 + "/per_clip_sim.jsonl"):
    man += [json.loads(l) for l in open(R57 + ("/manifest_sim_v2.jsonl" if os.path.exists(R57 + "/manifest_sim_v2.jsonl") else "/manifest_sim.jsonl"))]
    pc.update({(r["row"], r["split"], r["episode"], r["video"]): r for r in map(json.loads, open(R57 + "/per_clip_sim.jsonl"))})
# D-373 (11-04): R2 test300 passes ('27B R2 s0/s1/s2'); manifest/per-clip under EXP-057/e
if os.path.exists(R57 + "/per_clip_r2.jsonl"):
    man += [json.loads(l) for l in open(R57 + "/manifest_r2.jsonl")]
    pc.update({(r["row"], r["split"], r["episode"], r["video"]): r for r in map(json.loads, open(R57 + "/per_clip_r2.jsonl"))})
# ctl pool row (EXP-002 test-ctl, 16 single controlled renders per task): per-clip manifest/per-clip files; gate and m0.1.4 Pass per clip come from the manifest (a1_ctl_clips.jsonl)
CTL = "Controlled render (single sample)"
if os.path.exists(R + "/per_clip_ctl.jsonl"):
    man += [json.loads(l) for l in open(R + "/manifest_ctl.jsonl")]
    pc.update({(r["row"], r["split"], r["episode"], r["video"]): r for r in map(json.loads, open(R + "/per_clip_ctl.jsonl"))})
# 33 missing clips re-rendered (sha-identical) and measured: override the 'technical: no measurement' rows
if os.path.exists(R + "/per_clip_rerender.jsonl"):
    pc.update({(r["row"], r["split"], r["episode"], r["video"]): r for r in map(json.loads, open(R + "/per_clip_rerender.jsonl"))})
if os.path.exists(R + "/per_clip_3.jsonl"): pc.update({(r["row"], r["split"], r["episode"], r["video"]): r for r in map(json.loads, open(R + "/per_clip_3.jsonl"))})
CKP = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
# pick rows (delivered clip is NOT the episode's final video): gate and official Pass must come from the picked clip, not from the episode bill
OFFG = {}
import glob
for f in glob.glob(CKP + "/EXP-052/offline/gate_*.jsonl") + [CKP + "/EXP-024/r3/r3_gate.jsonl"]:
    for l in open(f):
        d = json.loads(l); OFFG[d["video_id"]] = bool(d["pass"])
R52 = json.load(open(PV + "/exp/results/EXP-052/readout_052.json"))["per_task_pass"]; ORD52 = {t: i for i, t in enumerate(R52["order"])}
R3B = json.load(open(PV + "/exp/results/EXP-024/r3/r3b_reselect_m014_offline.json"))["per_task"]
PICK = ("+measurement selection (Sim-only pool)", "+measurement selection (Unseen)")
def pick_official(row, task, video):
    if row == PICK[1]: return bool(R52["S_best8_m"][ORD52[task]])
    v = R3B[task]; i = int(video.rsplit("-v", 1)[1]) - 1
    return bool(v["clip_pass"][i])
for m in man: pass
clips = []
for i, m in enumerate(man):
    p = pc.get((m["row"], m["split"], m["episode"], m["video"])) or {}
    rec = {"row": m["row"], "split": m["split"], "task": m["task"], "episode": m["episode"], "video": m["video"], "category": p.get("category"), "subtype": p.get("subtype"), "pass_e_raw": bool(p.get("pass_e"))}
    gate = None; m014 = None
    d = m.get("episode_dir")
    if m.get("video") and m["row"] in PICK:
        try:
            sv = json.load(open(d + "/state.json"))["videos"].get(m["video"]) or {}
            g = (sv.get("gate") or {}).get("pass"); gate = bool(g) if g is not None else OFFG.get(m["video"])
            m014 = pick_official(m["row"], m["task"], m["video"])
        except Exception: gate = None
    elif m.get("video") and m["row"] == CTL:
        gate = bool(m.get("gate_pass")) if m.get("gate_pass") is not None else None; m014 = bool(m.get("m014_pass")) if m.get("m014_pass") is not None else None
    elif m.get("video") and d and os.path.exists(d + "/bill.json"):
        try:
            b = json.load(open(d + "/bill.json")); ref = hidden_ref(PV + "/data/physspec/v1", m["task"])
            gate = bool((b.get("gate") or {}).get("pass")); m014 = bool(score_bill(b, ref)["pass"])
        except Exception as e: gate = None
    rec["gate"] = gate; rec["m014_pass"] = m014
    rec["pass_e"] = bool(rec["pass_e_raw"] and gate)       # gated (headline); gate unknown (None) counts as not passed
    clips.append(rec)
with open(R + "/per_clip_m014.jsonl", "w") as f:
    for r in clips: f.write(json.dumps(r) + "\n")
by = collections.defaultdict(list)
for r in clips: by[(r["row"], r["split"])].append(r)
TASKS = {"test300": sorted({r["task"] for r in by[("Simulation-only", "test300")]}),
         "unseen300": sorted({r["task"] for r in by[("27B SFT start (Unseen)", "unseen300")]}),
         "hard76": sorted({r["task"] for r in by[("27B R2 s0 (Hard76)", "hard76")]})}
CATS = ["follows", "program_wrong", "off", "unverifiable", "technical", "not_delivered"]
def task_vec(row, split, fn, T=None):
    T = T or TASKS[split]; g = collections.defaultdict(list)
    for r in by.get((row, split), []):
        if r["video"]: g[r["task"]].append(fn(r))
    return np.array([np.mean(g[t]) if t in g else 0.0 for t in T]), np.array([t in g for t in T])
def cat_shares(row, split):
    T = TASKS[split]; out = {}
    for c in CATS:
        v, _ = task_vec(row, split, lambda r, c=c: float((r["category"] or "") == c))
        out[c] = float(v.mean())
    nd = 1 - sum(out[c] for c in CATS if c != "not_delivered") - 0  # undelivered tasks (no clip) counted here
    out["not_delivered"] = float(1 - sum(out[c] for c in CATS if c != "not_delivered"))
    return out
rng = np.random.default_rng(0)
def boot(a, b, B=10000):
    d = a - b; n = len(d); idx = rng.integers(0, n, (B, n)); s = d[idx].mean(1)
    return {"diff": float(d.mean()), "lo": float(np.percentile(s, 2.5)), "hi": float(np.percentile(s, 97.5)), "n_tasks": int(n)}
rows_out = {}
VOID = ("Codex+astra (run 1, 11 tasks)",)          # voided (D-363): kept in per_clip files, not in the summary
for (row, split), L in by.items():
    if row in VOID: continue
    pe, deliv = task_vec(row, split, lambda r: float(r["pass_e"]))
    pu, _ = task_vec(row, split, lambda r: float(r["pass_e_raw"]))
    pm, _ = task_vec(row, split, lambda r: float(bool(r["m014_pass"])))
    nclip = [r for r in L if r["video"]]
    dis = sum(1 for r in nclip if r["m014_pass"] is not None and bool(r["m014_pass"]) != r["pass_e"])
    # sensitivity: drop unverifiable clips
    pv_, _ = task_vec(row, split, lambda r: float(r["pass_e"]) if r["category"] != "unverifiable" else np.nan)
    sens = float(np.nanmean(np.where(deliv, pv_, np.nan))) if deliv.any() else None
    rows_out[f"{row} | {split}"] = {"tasks": len(TASKS[split]), "delivered_tasks": int(deliv.sum()), "clips": len(nclip), "pass_e_gated": float(pe.mean()), "pass_e_ungated": float(pu.mean()),
        "m014_pass": float(pm.mean()), "disagree_clips": dis, "shares": cat_shares(row, split), "pass_e_excl_unverifiable_among_delivered": sens}
def pair(name, ra, rb, split):
    if (ra, split) not in by or (rb, split) not in by: return {"pair": name, "error": "row missing"}
    a, da = task_vec(ra, split, lambda r: float(r["pass_e"])); b, db = task_vec(rb, split, lambda r: float(r["pass_e"]))
    out = {"pair": name, "split": split, "all_tasks": boot(a, b)}
    both = da & db
    if both.sum() < len(a): out["shared_delivered_tasks"] = boot(a[both], b[both])
    return out
def seedavg(prefix, split, fn=lambda r: float(r["pass_e"])):
    vs = [task_vec(f"{prefix}{s}", split, fn)[0] for s in ("s0", "s1", "s2")]
    return np.mean(vs, 0)
pairs = []
pairs.append(pair("Recon(locked) - Sim-only", "Reconciliation (locked)", "Simulation-only", "test300"))
pairs.append(pair("Recon w/ control edits - Sim-only", "Reconciliation w/ control edits", "Simulation-only", "test300"))
pairs.append(pair("Recon(Hard76,397B) - Sim-only(Hard76,397B)", "Reconciliation (Hard76, 397B FP8)", "Simulation-only (Hard76, 397B FP8)", "hard76"))
pairs.append(pair("Recon(Unseen, A_locked) - Sim-only(Unseen)", "Reconciliation (Unseen)", "Simulation-only (Unseen)", "unseen300"))
pairs.append(pair("+measurement selection(Unseen) - Sim-only(Unseen)", "+measurement selection (Unseen)", "Simulation-only (Unseen)", "unseen300"))
pairs.append(pair("Opus loop(locked) - Opus sim-only", "Claude Code+Opus 5.5 (locked)", "Claude Code+Opus 5.5 (sim-only)", "test300"))
pairs.append(pair("+measurement selection - Sim-only", "+measurement selection (Sim-only pool)", "Simulation-only", "test300"))
for a, b, nm in (("27B meas-filtered ", "27B VLM-filtered ", "27B meas-filtered - VLM-filtered"), ("27B meas-filtered ", "27B SFT start ", "27B meas-filtered - SFT start")):
    x, y = seedavg(a, "test300"), seedavg(b, "test300"); pairs.append({"pair": nm + " (test300, seed-mean per task)", "all_tasks": boot(x, y)})
for sp, ra, rb in (("unseen300", "27B meas-filtered (Unseen)", "27B SFT start (Unseen)"), ("hard76", "27B meas-filtered (Hard76)", "27B SFT start (Hard76)")):
    pairs.append(pair(f"27B meas-filtered - SFT start ({sp})", ra, rb, sp))
# appended last so the bootstrap rng stream of every earlier pair (already reported) is unchanged
for a, b, nm in (("27B meas-filtered ", "27B sim-filtered ", "27B meas-filtered - sim-filtered"), ("27B sim-filtered ", "27B SFT start ", "27B sim-filtered - SFT start"), ("27B sim-filtered ", "27B VLM-filtered ", "27B sim-filtered - VLM-filtered")):
    if any(r["row"].startswith("27B sim-filtered ") for r in man):
        x, y = seedavg(a, "test300"), seedavg(b, "test300"); pairs.append({"pair": nm + " (test300, seed-mean per task)", "all_tasks": boot(x, y)})
if ("27B R2 s0", "test300") in by:
    for a_, nm_ in (("27B SFT start ", "start"), ("27B VLM-filtered ", "VLM-filtered"), ("27B sim-filtered ", "sim-filtered"), ("27B meas-filtered ", "rft31_meas_hard")):
        pairs.append({"pair": f"27B R2 - {nm_} (test300, seed-mean per task)", "all_tasks": boot(seedavg("27B R2 ", "test300"), seedavg(a_, "test300"))})
    r2sum = {}
    for a_, nm_ in (("27B SFT start ", "start"), ("27B VLM-filtered ", "VLM-filtered"), ("27B sim-filtered ", "sim-filtered"), ("27B meas-filtered ", "rft31_meas_hard"), ("27B R2 ", "R2")):
        r2sum[nm_] = {"pass_e": float(seedavg(a_, "test300").mean()), "pass_e_ungated": float(seedavg(a_, "test300", lambda r: float(r["pass_e_raw"])).mean()),
                      "m014": float(seedavg(a_, "test300", lambda r: float(bool(r["m014_pass"]))).mean()),
                      "shares": {c: float(seedavg(a_, "test300", lambda r, c=c: float((r["category"] or "") == c)).mean()) for c in CATS}}
    for v_ in r2sum.values(): v_["shares"]["not_delivered"] = float(1 - sum(x for k, x in v_["shares"].items() if k != "not_delivered"))   # undelivered tasks have no clip row
    R2SUM = r2sum
else: R2SUM = None
if (CTL, "test300") in by:
    pairs.append(pair("Controlled render (single sample) - Simulation-only", CTL, "Simulation-only", "test300"))
    pairs.append(pair("Reconciliation (locked) - Controlled render (single sample)", "Reconciliation (locked)", CTL, "test300"))
json.dump({"spec": "EXP-083b section 4", "bootstrap": "paired over tasks, 10000, default_rng(0), 95%", "rows": rows_out, "pairs": pairs, "r2_summary_seedmean": R2SUM}, open(R + "/readout.json", "w"), indent=1, ensure_ascii=False)
for k, v in sorted(rows_out.items()): print(f"{k:62s} e={v['pass_e_gated']:.3f} (ungated {v['pass_e_ungated']:.3f}) m014={v['m014_pass']:.3f} dis={v['disagree_clips']} n={v['delivered_tasks']}/{v['tasks']}")
for p in pairs: print(json.dumps(p)[:260])
