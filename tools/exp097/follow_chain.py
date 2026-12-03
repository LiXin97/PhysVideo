""" 11-06: EXP-097 section 5 strict check e for event chains (ramp_box = E1, ball_chain = E2). New file; the frozen tools/exp083/follow_e.py is NOT touched
(thresholds copied from it, same rules: 2 / 5 px median / p90, coverage 60 %, contact 0.25 ball diameters, common shift 0.5 ball diameters, SHIFT_RULE 'residual').
Pure CPU, no hidden refs. Image rows v DOWN (callers flip the measurer's v-up tracks as run_e does).
judge(sim, tracks, window) -> {"verdict": "follows"|"off"|"unverifiable", "reasons": [...], "detail": {...}}
 sim   : sims/<sim_id>.json dict (scene, states {id: {pos, ...}}, events, phenomenon); object ids are the roles (checked: scene ids ball1/box1, ball1-3)
 tracks: {role: array(T,2) image-row convention, NaN = invalid}
 window: [w0, w1] measurer window (frames)

Stages (frames inclusive; c = sim contact frame; every contact must lie inside the window; a stage shorter than min_stage frames -> unverifiable):
 ramp_box : ball1 run w0..c | box1 rest w0..c-1 | box1 post c..w1 | contact ball1-box1 at c
 ball_chain: ball1 run w0..c12 | ball2 rest w0..c12-1 | ball2 mid c12..c23 | ball3 rest w0..c23-1 | ball3 post c23..w1 | contacts 1-2 at c12, 2-3 at c23
 the upstream ball after its collision is not checked (as in EXP-083b); detail records the stages that were checked.
Box: m0.2 tracks the mask centroid, not the 3D box centre. bias = median(track - projection) over the box's own rest stage minus the common shift; subtracted from the box
 track before it is compared (stages and contact distance). |bias| > box_bias_diam x ball1 diameter -> off (subtype box_bias). Ball diameter is always ball1's."""
import sys, numpy as np
sys.path.insert(0, (__import__("os").environ.get("SRM_REPO_ROOT", "<REPO_ROOT>") + ""))
from srm import camera
SHIFT_RULE = "residual"
TH = dict(med_px=2.0, p90_px=5.0, cover=0.60, shift_diam=0.5, contact_diam=0.25, min_stage=4, centre_px=0.5, box_bias_diam=0.5)
ROLES = {"ramp_box": ["ball1", "box1"], "ball_chain": ["ball1", "ball2", "ball3"]}


def _proj(sim, oid):
    cam = sim["scene"]["camera"]; pos = np.array(sim["states"][oid]["pos"], float)
    uv, _ = camera.project(pos, cam)
    return uv + TH["centre_px"]


def _ball_diam(sim, oid="ball1"):
    cam = sim["scene"]["camera"]; pos = np.array(sim["states"][oid]["pos"], float)
    rad = next(o["size"]["radius"] for o in sim["scene"]["objects"] if o["id"] == oid)
    return np.array([camera.sphere_px_diameter(p, rad, cam) for p in pos])


def _contact_frames(sim, a, b):
    return sorted(e["frame"] for e in sim["events"] if e.get("type") == "contact" and set(e.get("pair", [])) == {a, b})


def stages(sim, window):
    """-> (list of (name, role, f0, f1, kind), contacts [(frame, role_a, role_b)], unverifiable reasons)"""
    ph = sim["phenomenon"]; w0, w1 = window; bad = []
    if ph == "ramp_box":
        c = _contact_frames(sim, "ball1", "box1")
        if not c: return [], [], ["no ball1-box1 contact in sim"]
        c = c[0]
        st = [("ball1:run", "ball1", w0, c, "move"), ("box1:rest", "box1", w0, c - 1, "rest"), ("box1:post", "box1", c, w1, "move")]
        cons = [(c, "ball1", "box1")]
    else:
        c12, c23 = _contact_frames(sim, "ball1", "ball2"), _contact_frames(sim, "ball2", "ball3")
        if not c12 or not c23: return [], [], [f"contact missing in sim (ball1-ball2 {bool(c12)}, ball2-ball3 {bool(c23)})"]
        c12, c23 = c12[0], c23[0]
        if not c12 < c23: return [], [], [f"contact order wrong in sim (ball1-ball2 {c12}, ball2-ball3 {c23})"]
        st = [("ball1:run", "ball1", w0, c12, "move"), ("ball2:rest", "ball2", w0, c12 - 1, "rest"), ("ball2:mid", "ball2", c12, c23, "move"),
              ("ball3:rest", "ball3", w0, c23 - 1, "rest"), ("ball3:post", "ball3", c23, w1, "move")]
        cons = [(c12, "ball1", "ball2"), (c23, "ball2", "ball3")]
    for f, a, b in cons:
        if not (w0 <= f <= w1): bad.append(f"contact {a}-{b} at {f} outside window [{w0},{w1}]")
    for name, r, f0, f1, k in st:
        if f1 - f0 + 1 < TH["min_stage"]: bad.append(f"stage {name} shorter than {TH['min_stage']} frames ({f0}..{f1})")
    return st, cons, bad


def judge(sim, tracks, window):
    ph = sim.get("phenomenon")
    roles = ROLES.get(ph)
    if roles is None: return {"verdict": "unverifiable", "reasons": [f"phenomenon {ph}"], "detail": {}}
    miss = [r for r in roles if r not in tracks or tracks[r] is None or not np.isfinite(np.asarray(tracks[r], float)).any()]
    if miss: return {"verdict": "unverifiable", "reasons": [f"missing role track {miss}"], "detail": {}}
    gone = [r for r in roles if r not in sim["states"]]
    if gone: return {"verdict": "unverifiable", "reasons": [f"sim object missing for role {gone}"], "detail": {}}
    st, cons, bad = stages(sim, window)
    if bad: return {"verdict": "unverifiable", "reasons": bad, "detail": {}}
    proj = {r: _proj(sim, r) for r in roles}
    tr = {r: np.array(tracks[r], float) for r in roles}; T = min(len(tr[roles[0]]), len(proj[roles[0]]))
    reasons, detail = [], {"stages": [[n, r, f0, f1] for n, r, f0, f1, k in st]}
    for name, r, f0, f1, k in st:                                   # (iii) stage coverage
        f1 = min(f1, T - 1); fr = np.arange(f0, f1 + 1)
        cov = np.isfinite(tr[r][fr]).all(axis=1).mean() if len(fr) else 0.0; detail[f"cover:{name}"] = round(float(cov), 3)
        if cov < TH["cover"]: reasons.append(("U", f"coverage {cov:.2f} < {TH['cover']} in stage {name}"))
    if any(k == "U" for k, _ in reasons): return {"verdict": "unverifiable", "reasons": [m for _, m in reasons], "detail": detail}
    dev = {r: tr[r][:T] - proj[r][:T] for r in roles}
    # common shift: median over the ball stages (rest and move), all valid frames
    pool = []
    for name, r, f0, f1, k in st:
        if r.startswith("box"): continue
        sel = np.arange(f0, min(f1, T - 1) + 1); v = np.isfinite(dev[r][sel]).all(axis=1); pool.append(dev[r][sel][v])
    pool = np.concatenate(pool); shift = np.median(pool, axis=0)
    d1 = float(np.nanmedian(_ball_diam(sim)[max(window[0], 0):window[1] + 1]))
    sd = float(np.hypot(*shift)); big_shift = sd > TH["shift_diam"] * d1
    detail["common_shift_px"] = [round(float(shift[0]), 2), round(float(shift[1]), 2)]; detail["shift_over_diam"] = round(sd / d1, 3)
    if big_shift and SHIFT_RULE == "spec": return {"verdict": "unverifiable", "reasons": [f"common shift {sd:.1f}px > {TH['shift_diam']} ball diameters"], "detail": detail}
    bias = np.zeros(2)
    if ph == "ramp_box":                                            # box centroid vs 3D centre: remove the fixed offset measured on the box's own rest stage
        _, _, f0, f1, _ = next(s for s in st if s[1] == "box1" and s[4] == "rest")
        sel = np.arange(f0, min(f1, T - 1) + 1); v = np.isfinite(dev["box1"][sel]).all(axis=1)
        bias = np.median(dev["box1"][sel][v], axis=0) - shift
        detail["box_bias_px"] = [round(float(bias[0]), 2), round(float(bias[1]), 2)]; detail["box_bias_over_diam"] = round(float(np.hypot(*bias)) / d1, 3)
        if np.hypot(*bias) > TH["box_bias_diam"] * d1:
            return {"verdict": "off", "subtype": "box_bias", "reasons": [f"box1 centroid bias {np.hypot(*bias):.1f}px > {TH['box_bias_diam']} ball1 diameters"], "detail": detail}
    for name, r, f0, f1, k in st:                                   # (iv) per object per stage
        sel = np.arange(f0, min(f1, T - 1) + 1); d = dev[r][sel] - shift - (bias if r == "box1" else 0)
        e = np.hypot(*d.T); e = e[np.isfinite(e)]
        med, p90 = float(np.median(e)), float(np.percentile(e, 90)); detail[f"dev:{name}"] = [round(med, 2), round(p90, 2)]
        if med > TH["med_px"] or p90 > TH["p90_px"]: reasons.append(("O", f"{name}: median {med:.1f}px p90 {p90:.1f}px"))
    for cf, ra, rb in cons:                                         # contact centre distance
        sel = [f for f in (cf - 1, cf, cf + 1) if 0 <= f < T and np.isfinite(tr[ra][f]).all() and np.isfinite(tr[rb][f]).all()]
        if not sel: return {"verdict": "unverifiable", "reasons": [f"contact {ra}-{rb} frame has no valid centres"], "detail": detail}
        bb = bias if rb == "box1" else 0
        dm = np.median([np.hypot(*(tr[ra][f] - (tr[rb][f] - bb))) for f in sel]); ds = np.median([np.hypot(*(proj[ra][f] - proj[rb][f])) for f in sel])
        detail[f"contact_dist_px:{ra}-{rb}"] = [round(float(dm), 1), round(float(ds), 1)]
        if abs(dm - ds) > TH["contact_diam"] * d1: reasons.append(("O", f"contact {ra}-{rb} centre distance {dm:.1f} vs sim {ds:.1f}px"))
    if reasons: return {"verdict": "off", "subtype": ("shift_exceeded" if big_shift else "deviation"), "reasons": [m for _, m in reasons], "detail": detail}
    if big_shift: return {"verdict": "unverifiable", "reasons": [f"common shift {sd:.1f}px > {TH['shift_diam']} ball diameters"], "detail": detail}
    return {"verdict": "follows", "reasons": [], "detail": detail}
