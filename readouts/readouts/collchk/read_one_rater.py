#!/usr/bin/env python3
# 2026-11-06: collision check v1.1 with one annotator only (rules D-371, D-455 + addenda; the authors decided no second annotator). Committed before any answer was read. Run only after EEE-XIN's void report: COLL_VOID_OK=1.
# One person cannot pass or fail the registered line (two per segment). Descriptive: anchors, r, delta, ticks by m0.1.4 pass and fail, and the D-455 red line: ticked with a closest-frame gap above one frame's displacement >= 10 % of passed segments -> tell the authors.
# E_DRY=1: tracks only, no answer read, to test the gap arithmetic.
import collections, glob, json, math, os, sys
import numpy as np
PV = os.environ.get("SRM_REPO_ROOT", "<REPO_ROOT>"); CK = os.environ.get("SRM_RUNS_ROOT", "<RUNS_ROOT>")
DRY = os.environ.get("E_DRY") == "1"
K = json.load(open(PV + "/exp/results/COLLCHECK/key_research_only.json"))["keys"]; F = {c: v for c, v in K.items() if v["kind"] == "formal"}; ANC = {c: v for c, v in K.items() if v["kind"] == "anchor"}
vids = {v["video_id"] for v in F.values()}
pc = {}
for l in open(PV + "/exp/results/EXP-083/per_clip_m014.jsonl"):
    r = json.loads(l)
    if r.get("video") in vids and r.get("row") in ("Simulation-only", "Reconciliation (locked)"): pc[r["video"]] = r
tr = {}
# 2026-11-06, before any answer was read (Codex review-20261106-2003 + D-560): the simulation-only arm's tracks are in EXP-024/r3, the first version searched EXP-083 only (15 / 30). diam_px of those rows matches the key on 15 / 15.
for f in glob.glob(CK + "/EXP-083/**/out_*.jsonl", recursive=True) + [CK + "/EXP-024/r3/r3_meas_m014.jsonl"]:
    for l in open(f, errors="ignore"):
        if not any(v in l for v in vids): continue
        try: r = json.loads(l)
        except Exception: continue
        if r.get("video_id") in vids and r.get("tracks_px"): tr[r["video_id"]] = r
def step(x, f):
    """one frame's displacement of track x at frame f, from the next frame or else the previous one; None if neither is tracked. Never filled with 0: a filled 0 would turn any positive gap into a 'real' one."""
    for k in (f + 1, f - 1):
        if 0 <= k < len(x) and np.isfinite(x[k]).all() and np.isfinite(x[f]).all(): return float(np.hypot(*(x[k] - x[f])))
    return None
def gap(v):
    """closest-frame gap between the two balls in px, minus the larger per-frame displacement there. Positive: a real gap larger than the motion of one frame. above = None when the displacement of either ball is unknown."""
    r = tr.get(v["video_id"])
    if not r: return None
    a = [np.array([[np.nan, np.nan] if p is None else p for p in x], float) for x in list(r["tracks_px"].values())[:2]]; d = v["measurer"]["diam_px"]; rad = sum(d.values()) / 2
    dist = np.hypot(*(a[0] - a[1]).T)
    if not np.isfinite(dist).any(): return None
    f = int(np.nanargmin(dist)); g = float(dist[f]) - rad
    disp = [step(x, f) for x in a]
    if any(d_ is None for d_ in disp): return {"frame": f, "gap_px": round(g, 2), "one_frame_px": None, "above": None}
    disp = max(disp)
    return {"frame": f, "gap_px": round(g, 2), "one_frame_px": round(float(disp), 2), "above": g > disp}
G = {c: gap(v) for c, v in F.items()}
known = lambda c: bool(G[c]) and G[c]["above"] is not None
print(f"formal clips {len(F)}, with tracks {sum(x is not None for x in G.values())}, gap known {sum(known(c) for c in F)}, unknown {[F[c]['video_id'] for c in F if not known(c)]}, pass flags {len(pc)}, gap above one frame's motion {sum(bool(x and x['above']) for x in G.values())}; on passed clips {sum(bool(G[c] and G[c]['above']) for c, v in F.items() if pc.get(v['video_id'], {}).get('m014_pass'))} of {sum(bool(pc.get(v['video_id'], {}).get('m014_pass')) for v in F.values())}")
if DRY:
    print("DRY_DONE"); sys.exit(0)
assert os.environ.get("COLL_VOID_OK") == "1", "wait for the void report"
rows = {}; other_ver = collections.Counter()
for l in open(os.environ["COLL_RETURN"]):     # 2026-11-06, D-563, before any answer was read: the file is given at run time, the 18:24 copy (sha256 fe257f2f) is not the one to read. The rest of this script is unchanged.
    r = json.loads(l)
    if r.get("annotator") == 1 and str(r.get("page_ver")).startswith("collchk") and r.get("page_ver") != "collchk1-dd60658": other_ver[r.get("page_ver")] += 1     # the whole-string match below is deliberate (v1.1 only); a later site deploy changes the hash, so rows it would drop are counted here, the authors 11-06
    if r.get("page_ver") == "collchk1-dd60658" and r.get("annotator") == 1 and not (r.get("answer") or {}).get("practice"): rows[r["item_code"]] = r["answer"]
A = {c: a for c, a in rows.items() if c in ANC}; FR = {c: a for c, a in rows.items() if c in F}; print(f"annotator 1: formal {len(FR)}, anchors {len(A)}, other {len(rows) - len(FR) - len(A)}; rows under another collchk page_ver, not read: {dict(other_ver)}")
print(f"baseline, anchors ticked gap_throughout: {sum(bool(a.get('gap_throughout')) for a in A.values())} of {len(A)}")
def diam(p):
    return None if not p or not p.get("top") or not p.get("bottom") else float(np.hypot(p["top"][0] - p["bottom"][0], p["top"][1] - p["bottom"][1]))     # same as daily_qc_collcheck.py
def diam_ratio(c, a):
    """answer balls = list in page order, each {frames: {A: {top, bottom}, B: ...}}; key simulation.ball_order_page names them."""
    out = []; order = F[c]["simulation"]["ball_order_page"]
    for k, bl in enumerate(a.get("balls") or []):
        m = F[c]["measurer"]["diam_px"].get(order[k]); v = [d for d in (diam((bl.get("frames") or {}).get(f)) for f in ("A", "B")) if d]
        if m and v: out.append(m / float(np.median(v)))
    return out
R = [x for c, a in FR.items() for x in diam_ratio(c, a)]; D = []
for c, a in FR.items():
    t = F[c]["measurer"].get("contact_t_s")
    if t is None or a.get("contact_unclear") or a.get("contact_frame") is None: continue
    D.append(math.ceil(t * 16) - int(a["contact_frame"]))
print(f"r = measurer / human diameter: n {len(R)}, median {np.median(R) if R else float('nan'):.3f}, 5-95 % {np.round(np.percentile(R, [5, 95]), 3).tolist() if R else None}"); print(f"delta = measurer - human contact frame: n {len(D)}, median {np.median(D) if D else float('nan')}, |delta| <= 1: {100 * np.mean(np.abs(D) <= 1) if D else float('nan'):.1f}%; contact cannot tell {sum(bool(a.get('contact_unclear')) for a in FR.values())}")
tick = {c: bool(a.get("gap_throughout")) for c, a in FR.items()}; passed = {c: bool(pc.get(F[c]["video_id"], {}).get("m014_pass")) for c in FR}
for name, sel in (("passed m0.1.4", [c for c in FR if passed[c]]), ("did not pass", [c for c in FR if not passed[c]]), ("reconciliation", [c for c in FR if F[c]["arm"] == "recon"]), ("simulation-only", [c for c in FR if F[c]["arm"] == "sim"]), ("collision", [c for c in FR if F[c]["phenomenon"] == "collision"]), ("collision_projectile", [c for c in FR if F[c]["phenomenon"] == "collision_projectile"])):
    print(f"  ticked, {name}: {sum(tick[c] for c in sel)} of {len(sel)}")
red = [c for c in FR if tick[c] and passed[c] and known(c) and G[c]["above"]]; unk = [c for c in FR if tick[c] and passed[c] and not known(c)]; np_ = sum(passed.values())
print(f"D-455 line: ticked, passed, closest gap above one frame's motion: {len(red)} of {np_} passed = {100 * len(red) / max(np_, 1):.1f}%; ticked and passed with the gap unknown {len(unk)}, upper bound {100 * (len(red) + len(unk)) / max(np_, 1):.1f}% (line 10 %; one annotator, so stricter reading of 'both ticked' is not possible)"); print("  those clips", [(F[c]['video_id'], G[c]) for c in red], "unknown", [F[c]['video_id'] for c in unk])
print(f"ticked with the gap not above one frame's motion: {sum(tick[c] and known(c) and not G[c]['above'] for c in FR)}; not ticked with the gap above: {sum((not tick[c]) and known(c) and G[c]['above'] for c in FR)}; gap unknown among answered: {sum(not known(c) for c in FR)}")
print("READ_ONE_RATER_DONE")
